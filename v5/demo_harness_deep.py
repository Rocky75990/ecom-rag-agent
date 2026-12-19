# -*- coding: utf-8 -*-
"""v5 Harness 深化演示：原生 checkpoint（断点恢复）+ Agent 热插拔。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from agent import ConsultAgent  # noqa: E402
from recommend import RecommendAgent  # noqa: E402
from router import IntentRouter  # noqa: E402
from harness import Harness  # noqa: E402


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    router = IntentRouter(config)
    consult = ConsultAgent(config)
    recommend = RecommendAgent(config)
    ckpt = str(ROOT / "checkpoints.db")

    harness = Harness(
        {"consult": consult, "recommend": recommend}, router,
        checkpoint_path=ckpt,
    )

    print("=" * 66)
    print("① 原生 checkpoint：同一 session 多轮累积，可断点恢复")
    print("=" * 66)
    print("[第1轮] 我预算 200 以内")
    print("  A:", harness.run("我预算 200 以内", session_id="u1s1")[:70])
    print("[第2轮] 那它多重（指代，靠 checkpoint 累积的历史消解）")
    print("  A:", harness.run("那它多重", session_id="u1s1")[:70])

    # 模拟「重启」：新建一个 Harness，指向同一个 checkpoint 文件
    harness2 = Harness(
        {"consult": ConsultAgent(config), "recommend": RecommendAgent(config)},
        router, checkpoint_path=ckpt,
    )
    st = harness2.state("u1s1")
    print("\n[重启后恢复] checkpoint 里的对话状态：")
    for m in st.get("messages", []):
        print(f"    [{m['role']}] {m['content'][:40]}")

    print("\n" + "=" * 66)
    print("② Agent 热插拔：运行期注册/注销 Agent")
    print("=" * 66)
    print("初始 Agent:", list(harness2.agents.keys()))

    # 注册一个「问候」Agent，处理 greeting 类问题
    class GreetingAgent:
        name = "greeting"
        def run(self, question, history=None, profile=None):
            return "您好！我是智能客服，可以帮您咨询商品、推荐商品。"

    harness2.register("greeting", GreetingAgent())
    print("register 后 Agent:", list(harness2.agents.keys()))

    # 注销推荐 Agent
    harness2.unregister("recommend")
    print("unregister(recommend) 后 Agent:", list(harness2.agents.keys()))

    harness2.close()


if __name__ == "__main__":
    main()
