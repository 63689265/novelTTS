"""测试 novel_parser v3 —— 纯规则 + AI 增强对比"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from novel_parser import parse_novel, extract_speakers


def print_result(label, segments):
    speakers = extract_speakers(segments)
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  识别到 {len(speakers)} 个角色: {', '.join(speakers)}")
    print(f"  共 {len(segments)} 个片段")
    print(f"{'─'*60}")

    # 统计
    dialog_count = sum(1 for s in segments if s.is_dialog)
    narrated_dialog = sum(1 for s in segments if s.is_dialog and s.speaker == "旁白")
    identified_dialog = dialog_count - narrated_dialog

    print(f"  对话: {dialog_count} 段 | 已识别说话人: {identified_dialog} | 旁白对话: {narrated_dialog}")
    print(f"{'─'*60}")

    for i, seg in enumerate(segments):
        mark = "💬" if seg.is_dialog else "📖"
        speaker = seg.speaker.ljust(6)
        text = seg.text[:70] + ("..." if len(seg.text) > 70 else "")
        print(f"[{i:2d}] {mark} {speaker} | {text}")


def main():
    with open(os.path.join(os.path.dirname(__file__), "test_full.txt"), encoding="utf-8") as f:
        text = f.read()

    # 1. 纯规则
    segments = parse_novel(text)
    print_result("纯规则引擎", segments)

    # 2. 尝试 AI 增强
    use_enhancer = "--enhancer" in sys.argv

    if use_enhancer:
        print("\n\n🔍 检测 Ollama 可用性...")
        try:
            from speaker_enhancer import create_ollama_enhancer, make_enhancer_callback
            enhancer = create_ollama_enhancer()
            if enhancer:
                print("✅ Ollama 可用，启用 AI 增强...")
                callback = make_enhancer_callback(enhancer)
                segments_enhanced = parse_novel(text, enhancer=callback)
                print_result("纯规则 + AI 增强", segments_enhanced)

                # 对比差异
                print(f"\n{'='*60}")
                print("  差异对比（AI 修正的片段）")
                print(f"{'='*60}")
                for i in range(min(len(segments), len(segments_enhanced))):
                    if segments[i].speaker != segments_enhanced[i].speaker:
                        old = segments[i].speaker
                        new = segments_enhanced[i].speaker
                        text = segments[i].text[:50]
                        print(f"  [{i:2d}] {old} → {new} | {text}")
            else:
                print("❌ Ollama 不可用，跳过 AI 增强测试")
        except ImportError as e:
            print(f"❌ speaker_enhancer 不可用: {e}")

    # 3. 对比期望结果（如果有）
    expected = {
        38: "萧炎",      # 萧炎哥哥
        40: "萧炎",      # 我现在还有资格
        42: "萧薰儿",    # 萧炎哥哥，以前你
        44: "萧炎",      # 呵呵，自在人
        45: "萧薰儿",    # 萧炎哥哥，虽然
        47: "萧薰儿",    # 当年的萧炎哥哥
        48: "萧薰儿",    # 呵呵……
    }
    print(f"\n{'='*60}")
    print("  关键片段验证")
    print(f"{'='*60}")
    all_pass = True
    for idx, exp in expected.items():
        if idx < len(segments):
            actual = segments[idx].speaker
            status = "✅" if actual == exp else "❌"
            if actual != exp:
                all_pass = False
            text = segments[idx].text[:30]
            print(f"  {status} [{idx}] 期望={exp} 实际={actual} | {text}")
        else:
            print(f"  ⚠️  [{idx}] 片段不存在（总片段数: {len(segments)}）")
    print(f"\n  结果: {'全部通过 ✅' if all_pass else '存在差异 ❌'}")


if __name__ == "__main__":
    main()
