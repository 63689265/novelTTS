"""
Edge TTS 听书引擎
- 按音色映射合成段落音频
- 智能分段（避免单次请求过长）
- 音频拼接
"""

import asyncio
import re
import uuid
import os
import edge_tts
from dataclasses import dataclass
from typing import Optional
from novel_parser import Segment


# 中文音色推荐映射（默认）
DEFAULT_VOICE_MAP = {
    "旁白": "zh-CN-XiaoxiaoNeural",
    "主角男": "zh-CN-YunxiNeural",
    "主角女": "zh-CN-XiaoxiaoNeural",
    "次要男": "zh-CN-YunjianNeural",
    "次要女": "zh-CN-XiaoyiNeural",
    "老者": "zh-CN-YunyangNeural",
    "小孩": "zh-CN-YunxiaNeural",
}


# 可用音色列表（id, 中文名, 性别）
AVAILABLE_VOICES = [
    ("zh-CN-XiaoxiaoNeural", "晓晓（女·温暖）", "Female"),
    ("zh-CN-XiaoyiNeural", "小艺（女·活泼）", "Female"),
    ("zh-CN-YunjianNeural", "云健（男·激情）", "Male"),
    ("zh-CN-YunxiNeural", "云希（男·阳光）", "Male"),
    ("zh-CN-YunxiaNeural", "云夏（男·童声）", "Male"),
    ("zh-CN-YunyangNeural", "云扬（男·稳重）", "Male"),
    ("zh-CN-liaoning-XiaobeiNeural", "小北（东北女）", "Female"),
    ("zh-CN-shaanxi-XiaoniNeural", "小妮（陕西女）", "Female"),
    ("en-US-AriaNeural", "Aria（美·女）", "Female"),
    ("en-US-GuyNeural", "Guy（美·男）", "Male"),
    ("en-US-JennyNeural", "Jenny（美·女）", "Female"),
    ("en-US-RogerNeural", "Roger（美·男）", "Male"),
    ("en-GB-SoniaNeural", "Sonia（英·女）", "Female"),
    ("en-GB-RyanNeural", "Ryan（英·男）", "Male"),
    ("ja-JP-NanamiNeural", "七海（日·女）", "Female"),
    ("ja-JP-KeitaNeural", "圭太（日·男）", "Male"),
    ("ko-KR-SunhiNeural", "宣希（韩·女）", "Female"),
    ("fr-FR-DeniseNeural", "Denise（法·女）", "Female"),
]


@dataclass
class SynthesisResult:
    file_path: str
    total_chars: int
    total_segments: int
    speakers: list


class NovelTTSEngine:
    """小说 TTS 合成引擎"""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        self.voice_map: dict = {}
        self._rate = "+0%"
        self._volume = "+0%"
        self._pitch = "+0Hz"

    def set_voice_map(self, voice_map: dict):
        self.voice_map = voice_map

    def set_rate(self, rate: str):
        self._rate = rate

    def set_volume(self, volume: str):
        self._volume = volume

    def set_pitch(self, pitch: str):
        self._pitch = pitch

    def _get_voice(self, speaker: str) -> str:
        return self.voice_map.get(speaker, DEFAULT_VOICE_MAP.get(speaker, "zh-CN-XiaoxiaoNeural"))

    def _split_long_text(self, text: str, max_chars: int = 400) -> list:
        """将长文本拆分为多个短片段"""
        if len(text) <= max_chars:
            return [text]
        chunks = []
        pattern = re.compile(r'[^。！？.?!]{1,' + str(max_chars) + r'}(?:[。！？.?!]|$)')
        for m in pattern.finditer(text):
            chunk = m.group().strip()
            if chunk:
                chunks.append(chunk)
        return chunks if chunks else [text[:max_chars]]

    async def _synthesize_chunk(self, text: str, voice: str, output_file: str):
        """合成单个文本块"""
        communicate = edge_tts.Communicate(
            text, voice,
            rate=self._rate,
            volume=self._volume,
            pitch=self._pitch
        )
        await communicate.save(output_file)

    async def synthesize_novel(self, segments: list, filename: str = None, progress_callback=None) -> SynthesisResult:
        """将小说片段合成音频"""
        try:
            from pydub import AudioSegment as PydubSegment
            has_pydub = True
        except ImportError:
            has_pydub = False

        if not filename:
            filename = f"novel_{uuid.uuid4().hex[:8]}.mp3"
        output_path = os.path.join(self.output_dir, filename)
        os.makedirs(self.output_dir, exist_ok=True)

        speakers = list(dict.fromkeys(seg.speaker for seg in segments))
        tmp_files = []
        total_chars = 0

        try:
            total = len(segments)
            for i, seg in enumerate(segments):
                if progress_callback:
                    progress_callback(i, total, seg.speaker)

                voice = self._get_voice(seg.speaker)
                chunks = self._split_long_text(seg.text)

                for chunk in chunks:
                    tmp_file = os.path.join(self.output_dir, f"_tmp_{uuid.uuid4().hex}.mp3")
                    await self._synthesize_chunk(chunk, voice, tmp_file)
                    tmp_files.append(("audio", tmp_file))
                    total_chars += len(chunk)

                # 段落间添加停顿
                tmp_files.append(("pause", 400 if seg.is_dialog else 200))

            if has_pydub:
                # 使用 pydub 合并
                combined = PydubSegment.empty()
                for item_type, item in tmp_files:
                    if item_type == "audio":
                        if os.path.exists(item):
                            combined += PydubSegment.from_mp3(item)
                    else:
                        combined += PydubSegment.silent(duration=item)
                combined.export(output_path, format="mp3")
            else:
                # 降级：直接拼接二进制（不加停顿）
                with open(output_path, "wb") as out:
                    for item_type, item in tmp_files:
                        if item_type == "audio" and os.path.exists(item):
                            with open(item, "rb") as f:
                                out.write(f.read())

        finally:
            for item_type, item in tmp_files:
                if item_type == "audio" and os.path.exists(item):
                    try:
                        os.remove(item)
                    except Exception:
                        pass

        return SynthesisResult(
            file_path=output_path,
            total_chars=total_chars,
            total_segments=len(segments),
            speakers=speakers,
        )


async def generate_preview(text: str, voice: str, output_path: str, rate: str = "+0%", volume: str = "+0%", pitch: str = "+0Hz"):
    """生成预览音频（单段）"""
    communicate = edge_tts.Communicate(text[:200], voice, rate=rate, volume=volume, pitch=pitch)
    await communicate.save(output_path)
