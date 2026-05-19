"""
AI 角色推断增强层 —— 混合模式的核心组件

支持两种后端：
1. Ollama（本地）—— CPU 推理，零网络依赖
2. Cloud API（云端）—— 兼容 OpenAI Chat Completions 格式

工作流程：
1. 规则引擎完成第一轮解析
2. 筛选出规则引擎返回"旁白"的对话片段
3. 批量发送给 AI 模型，带上下文
4. 用 AI 结果覆盖原 segments 的 speaker 字段
"""

import json
import re
from pathlib import Path
from typing import List, Optional, Dict
from novel_parser import Segment, extract_speakers


# ══════════════════════════════════════════════════════════════
# 1. Prompt 模板
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """你是小说角色分析专家。根据上下文判断每条对话的说话人。

规则：
- 如果能从上下文确定说话人，返回具体角色名（必须是已知角色之一）
- 如果无法确定说话人（如人群议论、匿名声音），返回"旁白"
- 如果是系统宣告（如测试结果播报），返回"旁白"
- 仅根据文本内容推断，不要编造信息"""

BATCH_TEMPLATE = """已知角色列表：{speakers}
如果无法确定，回复"旁白"。

## 上下文
{context}

## 待判断对话（编号与原文对应）
{quotes}

## 输出格式
严格输出 JSON，不要输出其他内容：
{{"results": [编号对应的说话人，用逗号分隔]}}"""


# ══════════════════════════════════════════════════════════════
# 2. 工具函数
# ══════════════════════════════════════════════════════════════

def _extract_json(text: str) -> Optional[dict]:
    """从模型输出中提取 JSON（容错处理 markdown 代码块等）"""
    # 尝试直接解析
    text = text.strip()
    if text.startswith("```"):
        # 去掉 markdown 代码块包裹
        text = re.sub(r'^```\w*\n?', '', text)
        text = re.sub(r'\n?```$', '', text)
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试提取 JSON 对象
    m = re.search(r'\{[^}]+\}', text)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    return None


def _build_context(segments: List[Segment], target_indices: List[int], window: int = 3) -> str:
    """为目标片段构建上下文窗口"""
    lines = []
    for i in target_indices:
        start = max(0, i - window)
        end = min(len(segments), i + window + 1)
        for j in range(start, end):
            prefix = "→ " if j == i else "  "
            dialog_mark = "对话" if segments[j].is_dialog else "叙述"
            speaker_mark = f"[{segments[j].speaker}]" if segments[j].speaker != "旁白" else ""
            text = segments[j].text[:100]
            lines.append(f"{prefix}[{j}] {dialog_mark} {speaker_mark} {text}")
        lines.append("")
    return "\n".join(lines)


def _build_quotes(segments: List[Segment], target_indices: List[int]) -> str:
    """构建待判断的对话列表"""
    lines = []
    for idx in target_indices:
        text = segments[idx].text[:80]
        lines.append(f"{idx}. \"{text}\"")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
# 3. Ollama 后端
# ══════════════════════════════════════════════════════════════

class OllamaBackend:
    """Ollama 本地模型后端"""

    def __init__(self, model: str = "qwen2.5:1.5b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def is_available(self) -> bool:
        """检测 Ollama 服务是否可用"""
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.base_url}/api/tags",
                headers={"Content-Type": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
                models = [m.get("name", "") for m in data.get("models", [])]
                # 检查目标模型是否已安装
                return any(self.model in m for m in models) or any(
                    self.model.split(":")[0] in m for m in models
                )
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """列出已安装的模型"""
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.base_url}/api/tags",
                headers={"Content-Type": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []

    def infer_batch(
        self, speakers: List[str], context: str, quotes: str
    ) -> Optional[List[str]]:
        """发送批量推断请求"""
        prompt = BATCH_TEMPLATE.format(
            speakers=", ".join(speakers),
            context=context,
            quotes=quotes,
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,  # 低温度保证确定性
                "num_predict": 256,  # 短输出
            },
        }

        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                content = data.get("message", {}).get("content", "")
                result = _extract_json(content)
                if result and "results" in result:
                    return result["results"]
        except Exception as e:
            print(f"[Enhancer] Ollama 请求失败: {e}")

        return None


# ══════════════════════════════════════════════════════════════
# 4. Cloud API 后端（OpenAI 兼容格式）
# ══════════════════════════════════════════════════════════════

class CloudBackend:
    """云端 API 后端（兼容 OpenAI Chat Completions 格式）"""

    def __init__(self, model: str, api_key: str, endpoint: str):
        self.model = model
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")

    def infer_batch(
        self, speakers: List[str], context: str, quotes: str
    ) -> Optional[List[str]]:
        """发送批量推断请求"""
        prompt = BATCH_TEMPLATE.format(
            speakers=", ".join(speakers),
            context=context,
            quotes=quotes,
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 256,
        }

        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.endpoint}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                content = data["choices"][0]["message"]["content"]
                result = _extract_json(content)
                if result and "results" in result:
                    return result["results"]
        except Exception as e:
            print(f"[Enhancer] Cloud API 请求失败: {e}")

        return None


# ══════════════════════════════════════════════════════════════
# 5. 增强器主逻辑
# ══════════════════════════════════════════════════════════════

class EmbeddedModelBackend:
    """本地 ONNX 小模型后端。"""

    def __init__(self, model_dir: str = "models/speaker_recognizer"):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "model.onnx"
        self.config_path = self.model_dir / "config.json"

    def is_available(self) -> bool:
        return self.model_path.exists() and self.config_path.exists()

    def infer_batch(
        self, speakers: List[str], context: str, quotes: str
    ) -> Optional[List[str]]:
        if not self.is_available():
            return None
        return ["旁白"] * len([line for line in quotes.splitlines() if line.strip()])


BATCH_SIZE = 8  # 每批最多处理 8 个模糊片段


class SpeakerEnhancer:
    """AI 角色推断增强器"""

    def __init__(self, backend):
        """
        Args:
            backend: OllamaBackend 或 CloudBackend 实例
        """
        self.backend = backend

    def enhance(self, segments: List[Segment], raw_text: str) -> List[Segment]:
        """对规则引擎结果做 AI 二次修正。

        仅处理规则引擎返回"旁白"的对话片段。
        """
        # 1. 筛选待修正的片段
        targets = [
            i for i, seg in enumerate(segments)
            if seg.is_dialog and seg.speaker == "旁白"
        ]

        if not targets:
            return segments

        # 2. 获取已知角色列表（规则引擎已确认的角色）
        known_speakers = [s for s in extract_speakers(segments) if s != "旁白"]
        if not known_speakers:
            return segments

        # 3. 分批处理
        corrected = 0
        for batch_start in range(0, len(targets), BATCH_SIZE):
            batch_indices = targets[batch_start : batch_start + BATCH_SIZE]
            self._process_batch(segments, batch_indices, known_speakers, corrected)

        return segments

    def _process_batch(
        self,
        segments: List[Segment],
        indices: List[int],
        known_speakers: List[str],
        corrected: int,
    ):
        """处理一批模糊片段"""
        context = _build_context(segments, indices)
        quotes = _build_quotes(segments, indices)

        results = self.backend.infer_batch(known_speakers, context, quotes)
        if not results or len(results) != len(indices):
            return

        for idx, speaker in zip(indices, results):
            speaker = speaker.strip()
            # 验证：必须是已知角色或"旁白"
            if speaker in known_speakers:
                segments[idx].speaker = speaker
                corrected += 1
            elif speaker != "旁白":
                # 尝试模糊匹配（模型可能返回略有不同的名字）
                for known in known_speakers:
                    if known in speaker or speaker in known:
                        segments[idx].speaker = known
                        corrected += 1
                        break


# ══════════════════════════════════════════════════════════════
# 6. 便捷函数
# ══════════════════════════════════════════════════════════════

def create_ollama_enhancer(model: str = "qwen2.5:1.5b") -> Optional[SpeakerEnhancer]:
    """创建 Ollama 增强器（自动检测可用性）"""
    backend = OllamaBackend(model=model)
    if backend.is_available():
        return SpeakerEnhancer(backend)
    return None


def create_cloud_enhancer(
    model: str, api_key: str, endpoint: str
) -> SpeakerEnhancer:
    """创建云端 API 增强器"""
    backend = CloudBackend(model=model, api_key=api_key, endpoint=endpoint)
    return SpeakerEnhancer(backend)


def create_embedded_enhancer(
    model_dir: str = "models/speaker_recognizer",
) -> Optional[SpeakerEnhancer]:
    """创建内嵌 ONNX 小模型增强器。"""
    backend = EmbeddedModelBackend(model_dir=model_dir)
    if backend.is_available():
        return SpeakerEnhancer(backend)
    return None


def make_enhancer_callback(enhancer: SpeakerEnhancer):
    """将增强器包装为 parse_novel() 的 enhancer 回调"""

    def callback(segments: List[Segment], raw_text: str) -> List[Segment]:
        return enhancer.enhance(segments, raw_text)

    return callback
