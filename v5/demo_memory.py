# -*- coding: utf-8 -*-
"""v4 记忆/可观测演示：跨会话画像 + 真指代 + trace 成本 + checkpoint。

运行：python demo_memory.py（用独立 demo_sessions.db，不污染评测）
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from agent import ConsultAgent  # noqa: E402
from memory import SessionStore  # noqa: E402


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    demo_db = ROOT / "demo_sessions.db"
    if demo_db.exists():
        demo_db.unlink()
    store = SessionStore(demo_db)
    agent = ConsultAgent(config, store=store)

    print("=" * 64)
    print("① 跨会话记忆：用户 u1 会话1 说预算，会话2 自动召回")
    print("=" * 64)
    print("[会话1] 用户: 我预算 200 以内")
    print("  助手:", agent.answer("我预算 200 以内", session_id="s1", user_id="u1")[:70])
    print("  → 抽取并持久化画像:", store.get_profile("u1"))

    print("\n[会话2·新会话] 用户: 这款耳机多少钱")
    print("  助手:", agent.answer("这款耳机多少钱", session_id="s2", user_id="u1")[:120])

    print("\n" + "=" * 64)
    print("② 真指代：同一句「那它多重」，不同上下文给不同答案")
    print("=" * 64)
    earbud_hist = [
        {"role": "user", "content": "耳机续航怎么样"},
        {"role": "assistant", "content": "单次播放音乐约 7 小时。"},
    ]
    pb_hist = [
        {"role": "user", "content": "充电宝容量多少"},
        {"role": "assistant", "content": "电池容量 10000mAh。"},
    ]
    print("[耳机上下文]   那它多重 ->", agent.answer("那它多重", history=earbud_hist)[:60])
    print("[充电宝上下文] 那它多重 ->", agent.answer("那它多重", history=pb_hist)[:60])

    print("\n" + "=" * 64)
    print("③ 可观测：每轮 trace（耗时 / token / 成本）")
    print("=" * 64)
    total_cost = 0.0
    for t in store.traces():
        m = json.loads(t["meta"])
        total_cost += m.get("cost_yuan", 0.0)
        print(f"  [{t['session_id']}] intent={m.get('intent'):<8} product={str(m.get('product')):<5} "
              f"profile={m.get('profile') or '-'} | {m.get('latency_ms')}ms "
              f"tokens {m.get('tokens_in')}+{m.get('tokens_out')} cost ¥{m.get('cost_yuan')}")
    print(f"  累计成本：¥{total_cost:.6f}（演示用估算）")

    print("\n" + "=" * 64)
    print("④ checkpoint：从持久化会话恢复历史")
    print("=" * 64)
    print("  s1 历史:", store.get_history("s1"))


if __name__ == "__main__":
    main()
