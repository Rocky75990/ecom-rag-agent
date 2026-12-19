# -*- coding: utf-8 -*-
"""
v2 咨询 Agent：意图路由 + 工作流分派（不再用 v1 的 ReAct 工具循环）。

路由结果 -> 工作流：
- spec / policy -> RAG（BM25 检索 -> 有证据则回答，检索为空则拒答）
- price         -> 价格工具（动态事实走工具，不靠检索）
- complaint     -> 转人工
- out_of_scope  -> 拒答
"""
from db import BM25Retriever
from llm import build_llm
from router import IntentRouter

HANDOFF_MSG = "已为您转接人工客服，请稍候（将保留当前对话上下文）。"
REJECT_MSG = "抱歉，我目前无法回答这个问题。"


class ConsultAgent:
    def __init__(self, config, db=None):
        self.config = config
        self.llm = build_llm(config)
        self.retriever = db or BM25Retriever(
            k1=config.get("retrieval", {}).get("k1", 1.5),
            b=config.get("retrieval", {}).get("b", 0.75),
        )
        self.router = IntentRouter()
        self.top_k = config.get("retrieval", {}).get("top_k", 5)
        self.price = config.get("price", {"value": "199 元"})

    def _format_evidence(self, docs):
        return "\n".join(f"- [来源: {d['doc_id']}] {d['content']}" for d in docs)

    def answer(self, question, history=None):
        intent = self.router.route(question, history)
        workflow = self.router.workflow(intent)

        if workflow == "handoff":
            return HANDOFF_MSG
        if workflow == "price":
            return f"- [来源: 价格工具(mock)] 参考价格：{self.price['value']}（演示用 mock 数据，实际以下单页为准）"
        if workflow == "reject":
            return REJECT_MSG

        # rag 工作流
        docs = self.retriever.search(question, self.top_k)
        evidence = self._format_evidence(docs)
        return self.llm.answer(question, evidence, history)
