# -*- coding: utf-8 -*-
"""
语义检索对照演示：python eval/semantic_demo.py

对比 BM25（字面匹配）和混合检索（+ 向量）在「词义碰撞 / 语义改写」上的差别。
未启用向量时（embedding.provider=none），混合退化为纯 BM25，两者相同。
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
from hybrid import HybridRetriever  # noqa: E402
from embedding import build_embedding  # noqa: E402

QUERIES = [
    ("这款耳机支持无线充电吗？", "词义碰撞：应为「无法回答」，不应召回「真无线耳机」"),
    ("充满电一次能听多久？", "语义改写：应召回「续航时间」（字面没有「续航」）"),
    ("降噪效果怎么样？", "对照：字面「降噪」本就能命中"),
]


def show(label, docs):
    if not docs:
        print(f"    {label}: （无结果）")
        return
    for d in docs[:3]:
        print(f"    {label}: {d['doc_id']}  (score={d['score']})")


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    bm25 = BM25Retriever(k1=config["retrieval"].get("k1", 1.5), b=config["retrieval"].get("b", 0.75))
    emb = build_embedding(config)
    hybrid = HybridRetriever(bm25, emb, alpha=config["retrieval"].get("alpha", 0.7))

    status = "已启用" if emb.name != "none" else "未启用（混合退化为纯 BM25，语义题需先启用向量）"
    print(f"向量检索：{emb.name}  {status}\n")

    for q, note in QUERIES:
        print(f"[Q] {q}  ({note})")
        show("BM25  ", bm25.search(q, 3))
        show("Hybrid", hybrid.search(q, 3))
        print()


if __name__ == "__main__":
    main()
