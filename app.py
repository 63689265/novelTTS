"""
基于 Edge TTS 的智能听书 Web 应用
Flask 服务端
"""

import asyncio
import importlib
import json
import os
import sys
import threading
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

# 确保从正确目录加载 novel_parser
_this_dir = os.path.dirname(os.path.abspath(__file__))
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

import novel_parser as _np_module
importlib.reload(_np_module)  # 强制重新加载，避免缓存旧版
from novel_parser import extract_speakers, parse_novel
from tts_engine import AVAILABLE_VOICES, DEFAULT_VOICE_MAP, NovelTTSEngine, generate_preview

# AI 增强层（可选，默认关闭）
_enhancer_cache = {}  # type: dict[str, object]

app = Flask(__name__, template_folder="templates", static_folder="static")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 任务状态仓库（简单内存版，生产用 Redis）
task_store: dict = {}


# ─────────────────────────────────────────
# 页面路由
# ─────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ── 调试端点（生产环境删除）──
@app.route("/api/debug")
def api_debug():
    import novel_parser as nm
    import sys
    return jsonify({
        "novel_parser_file": nm.__file__,
        "python_version": sys.version,
    })


# ─────────────────────────────────────────
# API: 增强器状态检测
# ─────────────────────────────────────────
@app.route("/api/enhancer/status")
def api_enhancer_status():
    """检测 Ollama 可用性和已安装模型"""
    try:
        from speaker_enhancer import OllamaBackend
        backend = OllamaBackend()
        available = backend.is_available()
        models = backend.list_models() if available else []
        return jsonify({
            "ollama_available": available,
            "models": models,
        })
    except Exception as e:
        return jsonify({"ollama_available": False, "error": str(e)})


# ─────────────────────────────────────────
# API: 获取可用音色列表
# ─────────────────────────────────────────
@app.route("/api/voices")
def get_voices():
    voices = [
        {"id": v[0], "name": v[1], "gender": v[2]}
        for v in AVAILABLE_VOICES
    ]
    return jsonify(voices)


# ─────────────────────────────────────────
# API: 解析小说文本，返回段落 + 角色列表
# ─────────────────────────────────────────
@app.route("/api/parse", methods=["POST"])
def api_parse():
    # 每次请求强制重新加载最新的 novel_parser（解决热重载缓存问题）
    import importlib, novel_parser as _nm
    importlib.reload(_nm)
    _parse_novel = _nm.parse_novel
    _extract_speakers = _nm.extract_speakers

    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "文本不能为空"}), 400

    # 可选 AI 增强
    enhancer = None
    enhancer_config = data.get("enhancer_config")
    if enhancer_config:
        enhancer = _get_enhancer(enhancer_config)

    segments = _parse_novel(text, enhancer=enhancer)
    speakers = _extract_speakers(segments)

    # 自动推荐音色（按性别轮换）
    auto_map = {}
    male_voices = [v[0] for v in AVAILABLE_VOICES if v[2] == "Male"]
    female_voices = [v[0] for v in AVAILABLE_VOICES if v[2] == "Female"]
    male_idx = 0
    female_idx = 0

    for sp in speakers:
        if sp == "旁白":
            auto_map[sp] = "zh-CN-XiaoxiaoNeural"
        elif sp in DEFAULT_VOICE_MAP:
            auto_map[sp] = DEFAULT_VOICE_MAP[sp]
        else:
            # 轮换分配
            if male_idx <= female_idx:
                auto_map[sp] = male_voices[male_idx % len(male_voices)]
                male_idx += 1
            else:
                auto_map[sp] = female_voices[female_idx % len(female_voices)]
                female_idx += 1

    segs_preview = [
        {
            "text": seg.text[:80] + ("..." if len(seg.text) > 80 else ""),
            "speaker": seg.speaker,
            "is_dialog": seg.is_dialog,
            "idx": i,
        }
        for i, seg in enumerate(segments)
    ]

    return jsonify({
        "segments": segs_preview,
        "speakers": speakers,
        "auto_voice_map": auto_map,
        "total_chars": sum(len(s.text) for s in segments),
        "total_segments": len(segments),
    })


# ─────────────────────────────────────────
# API: 预览单个音色
# ─────────────────────────────────────────
@app.route("/api/preview", methods=["POST"])
def api_preview():
    data = request.get_json()
    voice = data.get("voice", "zh-CN-XiaoxiaoNeural")
    text = data.get("text", "你好，这是音色预览效果，请注意听。")
    rate = data.get("rate", "+0%")
    volume = data.get("volume", "+0%")
    pitch = data.get("pitch", "+0Hz")

    out_file = os.path.join(OUTPUT_DIR, f"preview_{uuid.uuid4().hex[:8]}.mp3")

    try:
        asyncio.run(generate_preview(text, voice, out_file, rate, volume, pitch))
        return send_file(out_file, mimetype="audio/mpeg", as_attachment=False)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────
# API: 开始合成任务
# ─────────────────────────────────────────
@app.route("/api/synthesize", methods=["POST"])
def api_synthesize():
    data = request.get_json()
    text = data.get("text", "").strip()
    voice_map = data.get("voice_map", {})
    rate = data.get("rate", "+0%")
    volume = data.get("volume", "+0%")
    pitch = data.get("pitch", "+0Hz")
    filename = data.get("filename", "")

    if not text:
        return jsonify({"error": "文本不能为空"}), 400

    task_id = uuid.uuid4().hex
    filename = filename.strip() or f"novel_{task_id[:8]}.mp3"
    if not filename.endswith(".mp3"):
        filename += ".mp3"

    task_store[task_id] = {
        "status": "pending",
        "progress": 0,
        "total": 0,
        "current_speaker": "",
        "file": None,
        "error": None,
    }

    # 后台线程运行异步任务
    def run_task():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            segments = parse_novel(text)
            task_store[task_id]["total"] = len(segments)
            task_store[task_id]["status"] = "running"

            engine = NovelTTSEngine(OUTPUT_DIR)
            engine.set_voice_map(voice_map)
            engine.set_rate(rate)
            engine.set_volume(volume)
            engine.set_pitch(pitch)

            def on_progress(cur, total, speaker):
                task_store[task_id]["progress"] = cur
                task_store[task_id]["current_speaker"] = speaker

            result = loop.run_until_complete(
                engine.synthesize_novel(segments, filename, progress_callback=on_progress)
            )
            task_store[task_id]["status"] = "done"
            task_store[task_id]["progress"] = result.total_segments
            task_store[task_id]["file"] = os.path.basename(result.file_path)
            task_store[task_id]["total_chars"] = result.total_chars
        except Exception as e:
            task_store[task_id]["status"] = "error"
            task_store[task_id]["error"] = str(e)
        finally:
            loop.close()

    t = threading.Thread(target=run_task, daemon=True)
    t.start()

    return jsonify({"task_id": task_id})


# ─────────────────────────────────────────
# API: 查询任务进度
# ─────────────────────────────────────────
@app.route("/api/task/<task_id>")
def api_task_status(task_id):
    task = task_store.get(task_id)
    if not task:
        return jsonify({"error": "任务不存在"}), 404
    return jsonify(task)


# ─────────────────────────────────────────
# API: 下载/播放音频
# ─────────────────────────────────────────
@app.route("/api/audio/<filename>")
def api_audio(filename):
    filepath = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "文件不存在"}), 404
    return send_file(filepath, mimetype="audio/mpeg", conditional=True)


# ─────────────────────────────────────────
# API: 列出已生成的音频
# ─────────────────────────────────────────
@app.route("/api/audio/list")
def api_audio_list():
    files = []
    for f in sorted(Path(OUTPUT_DIR).glob("*.mp3"), key=lambda x: x.stat().st_mtime, reverse=True):
        if not f.name.startswith(("preview_", "_tmp_")):
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "mtime": f.stat().st_mtime,
            })
    return jsonify(files[:20])


def _get_enhancer(config: dict):
    """根据配置创建增强器回调。
    config 格式：
    {
        "type": "ollama" | "cloud",
        "model": "qwen2.5:1.5b",           # Ollama 模型名
        "api_key": "sk-xxx",                # Cloud API key
        "endpoint": "https://api.xxx.com/v1" # Cloud API endpoint
    }
    """
    try:
        from speaker_enhancer import (
            create_ollama_enhancer, create_cloud_enhancer, make_enhancer_callback,
        )
    except ImportError:
        return None

    enh_type = config.get("type", "ollama")

    if enh_type == "ollama":
        model = config.get("model", "qwen2.5:1.5b")
        enh = create_ollama_enhancer(model=model)
        if enh:
            return make_enhancer_callback(enh)

    elif enh_type == "cloud":
        model = config.get("model", "deepseek-chat")
        api_key = config.get("api_key", "")
        endpoint = config.get("endpoint", "")
        if api_key and endpoint:
            enh = create_cloud_enhancer(model=model, api_key=api_key, endpoint=endpoint)
            return make_enhancer_callback(enh)

    return None


if __name__ == "__main__":
    print("🎧 小说听书工具已启动：http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
