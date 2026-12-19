# -*- coding: utf-8 -*-
"""v4 深化演示：语义级画像抽取 + 上下文压缩。

运行：python demo_compress.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from compress import compress_history, extract_profile_llm, estimate_tokens  # noqa: E402


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    rcfg = config.get("rerank", {})
    url = rcfg.get("url", "")
    key = os.environ.get("LLM_RERANK_API_KEY", "").strip()
    model = rcfg.get("model", "deepseek-chat")

    print("=" * 66)
    print("① 语义级画像抽取（LLM 多属性，替代早期正则只抽『预算』）")
    print("=" * 66)
    q = "我平时健身，预算 500 以内，想要个红色的耳机，跑步的时候戴"
    profile = extract_profile_llm(q, url, key, model)
    print("  用户:", q)
    print("  抽取画像:", profile)

    print("\n" + "=" * 66)
    print("② 上下文压缩（长对话超 token 预算 -> 摘要旧轮次）")
    print("=" * 66)
    history = [
        {"role": "user", "content": "你好，我想买个耳机"},
        {"role": "assistant", "content": "您好，这款绿联 HiTune T3 蓝牙耳机了解一下。"},
        {"role": "user", "content": "续航怎么样"},
        {"role": "assistant", "content": "单次播放音乐约 7 小时，搭配充电盒约 24 小时。"},
        {"role": "user", "content": "降噪呢"},
        {"role": "assistant", "content": "ANC 主动降噪，降噪深度 30dB。"},
        {"role": "user", "content": "单只多重"},
        {"role": "assistant", "content": "单只耳机约 4.3g。"},
        {"role": "user", "content": "充电多久"},
        {"role": "assistant", "content": "耳机充电约 1.5 小时。"},
        {"role": "user", "content": "保修多久"},
        {"role": "assistant", "content": "保修期 12 个月。"},
        {"role": "user", "content": "多少钱"},
        {"role": "assistant", "content": "参考价格 199 元。"},
    ]
    full = " ".join(m["content"] for m in history)
    print(f"  原始 {len(history)} 轮，约 {estimate_tokens(full):.0f} tokens")
    compressed = compress_history(history, max_tokens=50, url=url, api_key=key, model=model, keep_last=2)
    comp = " ".join(m["content"] for m in compressed)
    print(f"  压缩后 {len(compressed)} 条，约 {estimate_tokens(comp):.0f} tokens")
    for m in compressed:
        print(f"    [{m['role']}] {m['content'][:64]}")


if __name__ == "__main__":
    main()
