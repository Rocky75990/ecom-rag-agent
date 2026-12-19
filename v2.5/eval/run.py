# -*- coding: utf-8 -*-
"""评测入口：python eval/run.py [--mock] [--limit N] [--out PATH]

三个评测对象分开评（评测对象分离）：
1. 检索器：recall@k / precision@k / MRR
2. 意图路由：准确率
3. 回答质量：关键词 / 禁止词 / 引用

每次运行都会把结果写成 JSON（默认 eval/results/<时间戳>-<mode>-<fusion>.json），
便于对比两次改动的分数差。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # 统一 UTF-8 输出，避免中文乱码
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from db import BM25Retriever  # noqa: E402
from agent import ConsultAgent  # noqa: E402
from judge import Judge  # noqa: E402
from retriever_eval import evaluate, summarize  # noqa: E402

INTENT_NAMES = {"spec": "规格", "policy": "政策", "price": "价格", "complaint": "投诉", "out_of_scope": "超范围"}


def parse_args():
    p = argparse.ArgumentParser(description="跑 v2.5 评测集并出分")
    p.add_argument("--mock", action="store_true", help="强制走后缀 MockLLM，忽略 Key")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用，0 表示全跑）")
    p.add_argument("--out", default="", help="结果 JSON 路径，默认 eval/results/<时间戳>.json")
    return p.parse_args()


def main():
    args = parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    agent = ConsultAgent(config, force_mock=args.mock)
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.limit > 0:
        cases = cases[: args.limit]
    judge = Judge()

    llm_mode = "mock" if agent.llm.__class__.__name__ == "MockLLM" else "real"
    fusion = agent.retriever.fusion if agent.retriever.dense_enabled else "bm25-only"
    print(f"向量检索：{agent.embedding.name}   融合：{fusion}   生成：{llm_mode}")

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
            intent_err.append({
                "id": c["id"], "question": c["question"],
                "expected": c["intent"], "predicted": pred,
            })
    print(f"意图路由准确率：{intent_ok}/{len(cases)} = {intent_ok / len(cases) * 100:.1f}%")
    for e in intent_err:
        print(f"  - [{e['id']}] {e['question']} -> 期望 {INTENT_NAMES.get(e['expected'], e['expected'])}，"
              f"实际 {INTENT_NAMES.get(e['predicted'], e['predicted'])}")

    # 3) 回答质量
    print("\n" + "=" * 40)
    n = len(cases)
    n_pass = kw_pass = forb_pass = cite_pass = 0
    failures = []
    intent_stat = {}
    for c in cases:
        ans = agent.answer(c["question"], c.get("history"))
        r = judge.check(c, ans)
        n_pass += r["passed"]
        kw_pass += r["keyword_ok"]
        forb_pass += r["forbidden_ok"]
        cite_pass += r["citation_ok"]
        s = intent_stat.setdefault(c["intent"], [0, 0])
        s[1] += 1
        s[0] += r["passed"]
        if not r["passed"]:
            reasons = []
            if not r["keyword_ok"]:
                reasons.append(f"缺关键词 {r['missing_keywords']}")
            if not r["forbidden_ok"]:
                reasons.append(f"命中禁止词 {r['hit_forbidden']}")
            if not r["citation_ok"]:
                reasons.append("缺引用 [来源]")
            failures.append({
                "id": c["id"], "intent": c["intent"], "question": c["question"],
                "answer": ans, "reasons": reasons,
            })

    print(f"回答评测：{n} 条用例")
    print(f"总体通过率（关键词+禁止词+引用 全满足）：{n_pass}/{n} = {n_pass / n * 100:.1f}%")
    print(f"关键词命中率：{kw_pass}/{n} = {kw_pass / n * 100:.1f}%")
    print(f"禁止词合规率：{forb_pass}/{n} = {forb_pass / n * 100:.1f}%")
    print(f"引用覆盖率：{cite_pass}/{n} = {cite_pass / n * 100:.1f}%")

    print("\n按意图：")
    for it in ["spec", "policy", "price", "complaint", "out_of_scope"]:
        if it in intent_stat:
            p, tot = intent_stat[it]
            print(f"  {INTENT_NAMES.get(it, it)}({it}): {p}/{tot} = {p / tot * 100:.1f}%")

    if failures:
        print("\n未通过用例：")
        for f in failures:
            print(f"  - [{f['id']}] {f['question']} -> {'; '.join(f['reasons'])}")

    # ---- 落盘 ----
    retr = rows or []
    avg = lambda k: round(sum(r[k] for r in retr) / len(retr), 3) if retr else 0.0
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "embedding": agent.embedding.name,
        "fusion": fusion,
        "llm_mode": llm_mode,
        "thresholds": {"min_bm25": agent.min_bm25, "min_dense": agent.min_dense},
        "retrieval": {
            "cases": len(retr),
            "recall@5": avg("recall"),
            "precision@5": avg("precision"),
            "mrr": avg("rr"),
        },
        "router": {"total": n, "correct": intent_ok,
                   "accuracy": round(intent_ok / n * 100, 1), "errors": intent_err},
        "answer": {
            "total": n, "passed": n_pass, "pass_rate": round(n_pass / n * 100, 1),
            "keyword": round(kw_pass / n * 100, 1),
            "forbidden": round(forb_pass / n * 100, 1),
            "citation": round(cite_pass / n * 100, 1),
            "by_intent": {k: {"pass": v[0], "total": v[1]} for k, v in intent_stat.items()},
            "failures": failures,
        },
    }
    out = Path(args.out) if args.out else (
        HERE / "results" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{llm_mode}-{fusion}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
