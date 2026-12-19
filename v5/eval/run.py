# -*- coding: utf-8 -*-
"""评测入口：python eval/run.py

三个评测对象分开评（评测对象分离）：
1. 检索器：recall@k / precision@k / MRR
2. 意图路由：准确率
3. 回答质量：关键词 / 禁止词 / 引用
"""
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from db import BM25Retriever  # noqa: E402
from agent import ConsultAgent  # noqa: E402
from recommend import RecommendAgent  # noqa: E402
from harness import Harness  # noqa: E402
from judge import Judge  # noqa: E402
from retriever_eval import evaluate, summarize  # noqa: E402

INTENT_NAMES = {"spec": "规格", "policy": "政策", "price": "价格", "complaint": "投诉", "recommend": "推荐", "unknown": "未识别"}


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    agent = ConsultAgent(config)
    harness = Harness(
        {"consult": agent, "recommend": RecommendAgent(config)},
        agent.router, agent.store,
    )
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    judge = Judge()

    print(f"向量检索：{agent.embedding.name} | rerank：{agent.reranker.name}")

    # 1) 检索评测
    print("=" * 40)
    rows = evaluate(agent.retriever, cases, top_k=agent.top_k)
    summarize(rows)

    # 2) 意图路由准确率
    print("\n" + "=" * 40)
    intent_ok = 0
    intent_err = []
    for c in cases:
        pred = agent.router.route(c["question"], c.get("history"))
        if pred == c["intent"]:
            intent_ok += 1
        else:
            intent_err.append((c["id"], c["question"], c["intent"], pred))
    print(f"意图路由准确率：{intent_ok}/{len(cases)} = {intent_ok / len(cases) * 100:.1f}%")
    if intent_err:
        for cid, q, exp, pred in intent_err:
            print(f"  - [{cid}] {q} -> 期望 {INTENT_NAMES.get(exp, exp)}，实际 {INTENT_NAMES.get(pred, pred)}")

    # 3) 回答质量
    print("\n" + "=" * 40)
    n = len(cases)
    n_pass = kw_pass = forb_pass = cite_pass = 0
    failures = []
    intent_stat = {}
    for c in cases:
        ans = harness.run(c["question"], c.get("history"))
        r = judge.check(c, ans)
        n_pass += r["passed"]
        kw_pass += r["keyword_ok"]
        forb_pass += r["forbidden_ok"]
        cite_pass += r["citation_ok"]
        s = intent_stat.setdefault(c["intent"], [0, 0])
        s[1] += 1
        s[0] += r["passed"]
        if not r["passed"]:
            failures.append((c["id"], c["question"], r))

    print(f"回答评测：{n} 条用例")
    print(f"总体通过率（关键词+禁止词+引用 全满足）：{n_pass}/{n} = {n_pass / n * 100:.1f}%")
    print(f"关键词命中率：{kw_pass}/{n} = {kw_pass / n * 100:.1f}%")
    print(f"禁止词合规率：{forb_pass}/{n} = {forb_pass / n * 100:.1f}%")
    print(f"引用覆盖率：{cite_pass}/{n} = {cite_pass / n * 100:.1f}%")

    print("\n按意图：")
    for it in ["spec", "policy", "price", "complaint", "recommend", "unknown"]:
        if it in intent_stat:
            p, tot = intent_stat[it]
            print(f"  {INTENT_NAMES.get(it, it)}({it}): {p}/{tot} = {p / tot * 100:.1f}%")

    if failures:
        print("\n未通过用例：")
        for cid, q, r in failures:
            reasons = []
            if not r["keyword_ok"]:
                reasons.append(f"缺关键词 {r['missing_keywords']}")
            if not r["forbidden_ok"]:
                reasons.append(f"命中禁止词 {r['hit_forbidden']}")
            if not r["citation_ok"]:
                reasons.append("缺引用 [来源]")
            print(f"  - [{cid}] {q} -> {'; '.join(reasons)}")


if __name__ == "__main__":
    main()
