# -*- coding: utf-8 -*-
"""v5 多 Agent 演示：Harness（LangGraph）调度 consult + recommend 两个 Agent。"""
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
from memory import SessionStore  # noqa: E402


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    demo_db = ROOT / "demo_sessions.db"
    if demo_db.exists():
        demo_db.unlink()
    store = SessionStore(demo_db)

    consult = ConsultAgent(config, store=store)
    recommend = RecommendAgent(config)
    router = IntentRouter(config)
    harness = Harness({"consult": consult, "recommend": recommend}, router, store)

    print("=" * 66)
    print("v5 多 Agent：Harness（LangGraph）调度")
    print("=" * 66)
    print("已注册 Agent:", list(harness.agents.keys()))

    print("\n① 推荐类 -> recommend Agent")
    print("  Q: 帮我推荐个耳机（画像：预算 200 以内、偏好健身）")
    print("  A:", harness.run("帮我推荐个耳机", profile={"预算": "200 元以内", "偏好": "健身"}, session_id="s1")[:100])

    print("\n② 咨询类 -> consult Agent")
    print("  Q: 耳机续航多久")
    print("  A:", harness.run("耳机续航多久", session_id="s2")[:90])

    print("\n③ 共享观测：trace 记录每次分派到哪个 Agent")
    for t in store.traces():
        m = json.loads(t["meta"])
        print(f"  [{t['session_id']}] agent={t['node']:<10} intent={m.get('intent')} latency={m.get('latency_ms')}ms")


if __name__ == "__main__":
    main()
