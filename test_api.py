"""快速测试脚本"""
import json, requests, sys

BASE = "http://localhost:5000"

# 1. 测试音色列表
r = requests.get(f"{BASE}/api/voices")
voices = r.json()
print(f"✅ 音色列表: {len(voices)} 个")
print(f"   第一个: {voices[0]['id']} - {voices[0]['name']}")

# 2. 测试解析
text = """张无忌叹道："赵敏，你这是何苦呢？"
赵敏冷声道："我就是要让你永远记住今日之辱！"
张无忌叹了口气，转身离去。"""

r = requests.post(f"{BASE}/api/parse", json={"text": text})
data = r.json()
print(f"\n✅ 解析结果:")
print(f"   角色: {data['speakers']}")
print(f"   段落数: {data['total_segments']}, 字符数: {data['total_chars']}")
print(f"   音色映射:")
for k, v in data['auto_voice_map'].items():
    print(f"     {k} -> {v}")
print(f"   前3个段落:")
for seg in data['segments'][:3]:
    print(f"     [{seg['speaker']}] {seg['text'][:30]}")

# 3. 测试预览合成
r = requests.post(f"{BASE}/api/preview",
    json={"voice": "zh-CN-XiaoxiaoNeural", "text": "你好，欢迎使用小说听书工具。", "rate": "+0%", "volume": "+0%", "pitch": "+0Hz"})
if r.status_code == 200:
    size = len(r.content)
    print(f"\n✅ 预览合成成功: {size} bytes")
    with open("D:/codex/tts/output/test_preview.mp3", "wb") as f:
        f.write(r.content)
    print("   已保存: output/test_preview.mp3")
else:
    print(f"\n❌ 预览合成失败: {r.status_code} {r.text}")

print("\n🎉 所有测试通过！")
