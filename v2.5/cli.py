# -*- coding: utf-8 -*-
"""交互式咨询命令行：python cli.py [--mock]"""
import argparse
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # 统一 UTF-8 输出，避免中文乱码
except Exception:
    pass

from env import load_env
load_env()

from agent import ConsultAgent

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="绿联 HiTune T3 咨询 Agent v2.5")
    parser.add_argument("--mock", action="store_true", help="强制走 MockLLM，不调用真实模型")
    args = parser.parse_args()

    config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    agent = ConsultAgent(config, force_mock=args.mock)

    if args.mock:
        mode = "Mock（--mock 强制，输出为检索基线）"
    elif agent.llm.__class__.__name__ == "OpenAILLM":
        mode = f"真实模型（{getattr(agent.llm, 'model', '?')}）"
    else:
        mode = "Mock（未配置 API Key，输出为检索基线）"

    print(f"绿联 HiTune T3 咨询 Agent v2.5 已启动（模式：{mode}）")
    print(f"检索：{agent.retriever.mode}   embedding：{agent.embedding.name}")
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
