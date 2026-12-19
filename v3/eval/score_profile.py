# -*- coding: utf-8 -*-
"""分数分布分析：python eval/score_profile.py [--mock]

用途：在定阈值之前先看真实分布，避免拍脑袋写 min_score。
输出：
1. 每条带 gold 的用例的 top1/top2（bm25 原始分 / 稠密余弦 / 归一融合分）；
2. 分位数汇总，用于确定 min_bm25 / min_dense；
3. 一组「无证据问题」的探针，看阈值能否挡住。

--mock 只影响 LLM，不影响检索分数。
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
from embedding import build_embedding  # noqa: E402
from hybrid import HybridRetriever  # noqa: E402

PROBES = [
    "这款耳机能煮咖啡吗？",
    "支持太阳能充电吗？",
    "能当手电筒用吗？",
    "这款耳机支持无线充电吗？",
]


def pct(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def row(docs):
    if not docs:
        return None, None
    return docs[0], (docs[1] if len(docs) > 1 else None)


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    rc = config.get("retrieval", {})
    bm25 = BM25Retriever(k1=rc.get("k1", 1.5), b=rc.get("b", 0.75))
    emb = build_embedding(config)
    retriever = HybridRetriever(
        bm25, emb,
        alpha=rc.get("alpha", 0.7),
        fusion=rc.get("fusion", "weighted"),
        rrf_k=rc.get("rrf_k", 60),
    )
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))

    print(f"embedding={emb.name}  fusion={retriever.fusion}  alpha={retriever.alpha}")
    print(f"切片数={bm25.count()}  用例={len(cases)}\n")

    print("== 带 gold 标注用例的 top1/top2 ==")
    print(f"{'id':9} {'bm25_1':>7} {'bm25_2':>7} {'cos_1':>6} {'cos_2':>6} {'gap':>6}  gold命中")
    b1, c1, gaps = [], [], []
    for c in cases:
        gold = c.get("gold_docs") or []
        if not gold:
            continue
        docs = retriever.search(c["question"], 5)
        t1, t2 = row(docs)
        if not t1:
            print(f"{c['id']:9} {'-':>7} {'-':>7} {'-':>6} {'-':>6} {'-':>6}  未召回")
            continue
        gap = round(t1["norm"] - (t2["norm"] if t2 else 0.0), 4)
        hit = "是" if t1["doc_id"] in gold else ("部分" if set(gold) & {d["doc_id"] for d in docs} else "否")
        print(f"{c['id']:9} {t1['bm25']:7.3f} {(t2['bm25'] if t2 else 0):7.3f} "
              f"{t1['dense']:6.3f} {(t2['dense'] if t2 else 0):6.3f} {gap:6.3f}  {hit}")
        b1.append(t1["bm25"])
        if retriever.dense_enabled:
            c1.append(t1["dense"])
        gaps.append(gap)

    print("\n== 分位数（gold 用例 top1）==")
    for name, vals in (("bm25", b1), ("cos", c1), ("gap", gaps)):
        if not vals:
            continue
        print(f"  {name:5} min={min(vals):.3f} p10={pct(vals,0.1):.3f} "
              f"p50={pct(vals,0.5):.3f} max={max(vals):.3f}")

    print("\n== 无证据探针（看能不能被阈值挡住）==")
    print(f"{'query':22} {'bm25':>7} {'cos':>6} {'norm':>6}  top1")
    for q in PROBES:
        docs = retriever.search(q, 3)
        if not docs:
            print(f"{q:22} {'-':>7} {'-':>6} {'-':>6}  （无结果）")
            continue
        d = docs[0]
        print(f"{q:22} {d['bm25']:7.3f} {d['dense']:6.3f} {d['norm']:6.3f}  {d['doc_id']}")


if __name__ == "__main__":
    main()
