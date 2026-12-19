# -*- coding: utf-8 -*-
"""
v2.5 咨询 Agent：意图路由 + 工作流分派 + 混合检索（BM25 + 向量）。

路由结果 -> 工作流：
- spec / policy -> RAG（混合检索 -> 证据达标则回答，否则拒答）
- price         -> 价格工具
- complaint     -> 转人工
- out_of_scope  -> 拒答

拒答判据（v2.5 修正版）：
旧版用融合分 `score >= 0.4`，但融合分尺度随查询漂移，实测几乎所有结果都过线，等于没设阈值。
现在改为「双信号绝对阈值」：
- BM25 原始分 >= min_bm25（字面证据），或
- 稠密余弦 >= min_dense（语义证据，仅在启用向量时）
任一满足即认为存在有效证据，两者都不满足才拒答。
已知局限：字面与语义都「像」但答案不在库里的问题（如「支持无线充电吗」），
阈值挡不住，需要 v3 的 rerank / 证据判定层。
"""
from db import BM25Retriever
from llm import build_llm
from router import IntentRouter
from embedding import build_embedding
from hybrid import HybridRetriever

HANDOFF_MSG = "已为您转接人工客服，请稍候（将保留当前对话上下文）。"
REJECT_MSG = "抱歉，我目前无法回答这个问题。"


class ConsultAgent:
    def __init__(self, config, db=None, force_mock=False):
        self.config = config
        self.llm = build_llm(config, force_mock=force_mock)
        rc = config.get("retrieval", {})
        bm25 = db or BM25Retriever(k1=rc.get("k1", 1.5), b=rc.get("b", 0.75))
        self.embedding = build_embedding(config)
        self.retriever = HybridRetriever(
            bm25, self.embedding,
            alpha=rc.get("alpha", 0.7),
            fusion=rc.get("fusion", "rrf"),
            rrf_k=rc.get("rrf_k", 60),
        )
        self.router = IntentRouter()
        self.top_k = rc.get("top_k", 5)
        self.min_bm25 = rc.get("min_bm25", 2.5)
        self.min_dense = rc.get("min_dense", 0.45)
        self.evidence_top_n = rc.get("evidence_top_n", 3)
        self.evidence_rel = rc.get("evidence_rel", 0.7)
        self.price = config.get("price", {"value": "199 元"})

    def _format_evidence(self, docs):
        return "\n".join(f"- [来源: {d['doc_id']}] {d['content']}" for d in docs)

    def _has_evidence(self, docs):
        if not docs:
            return False
        top = docs[0]
        bm_ok = top["bm25"] >= self.min_bm25
        dense_ok = self.retriever.dense_enabled and top["dense"] >= self.min_dense
        return bm_ok or dense_ok

    def _filter_docs(self, docs):
        """两道裁剪，避免把噪音塞给生成器：
        1. 绝对门槛：bm25 >= min_bm25 或 cos >= min_dense；
        2. 相对门槛：融合分不低于 top1 的 evidence_rel 倍，且最多留 evidence_top_n 条。
        """
        usable = [
            d for d in docs
            if d["bm25"] >= self.min_bm25
            or (self.retriever.dense_enabled and d["dense"] >= self.min_dense)
        ]
        if not usable:
            return []
        floor = self.evidence_rel * usable[0]["norm"]
        return [d for d in usable if d["norm"] >= floor][: self.evidence_top_n]

    def answer(self, question, history=None):
        intent = self.router.route(question, history)
        workflow = self.router.workflow(intent)

        if workflow == "handoff":
            return HANDOFF_MSG
        if workflow == "price":
            return f"- [来源: 价格工具(mock)] 参考价格：{self.price['value']}（演示用 mock 数据，实际以下单页为准）"
        if workflow == "reject":
            return REJECT_MSG

        docs = self.retriever.search(question, self.top_k)
        if not self._has_evidence(docs):
            return REJECT_MSG
        evidence = self._format_evidence(self._filter_docs(docs))
        return self.llm.answer(question, evidence, history)
