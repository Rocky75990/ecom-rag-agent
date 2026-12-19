# -*- coding: utf-8 -*-
"""交互式咨询命令行：python cli.py"""
import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # 统一 UTF-8 输出，避免中文乱码
except Exception:
    pass

from agent import ConsultAgent

BASE = Path(__file__).resolve().parent


def main():
    config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    agent = ConsultAgent(config)

    key = os.environ.get("LLM_API_KEY", config.get("llm", {}).get("api_key", "")).strip()
    mode = "真实模型" if key else "Mock（未配置 API Key，输出为检索基线）"

    print(f"绿联 HiTune T3 咨询 Agent v2 已启动（模式：{mode}）")
    print("输入问题回车提问；输入 exit 退出。\n")

    while True:
        q = input("你：").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        if not q:
            continue
        a = agent.answer(q)
        print(f"AI：{a}\n")


if __name__ == "__main__":
    main()
