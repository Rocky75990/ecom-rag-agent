# -*- coding: utf-8 -*-
"""
v3 咨询 Agent：显式状态机工作流 + 混合检索 + 交叉编码 rerank。

工作流（节点 -> 边）：
  START -> route
  route --conditional--> price | handoff | retrieve
  retrieve -> rerank -> generate -> END

和 LangGraph 的关系：workflow.py 是这个状态机的最小实现，
生产环境可整体替换为 langgraph（StateGraph + add_node + add_edge + checkpoint）。
"""
from db import BM25Retriever
from llm import build_llm
from router import IntentRouter
from embedding import build_embedding
from hybrid import HybridRetriever
from rerank import build_reranker
from workflow import Workflow

HANDOFF_MSG = "已为您转接人工客服，请稍候（将保留当前对话上下文）。"
REJECT_MSG = "抱歉，我目前无法回答这个问题。"


class ConsultAgent:
    def __init__(self, config, db=None):
        self.config = config
        self.llm = build_llm(config)
        bm25 = db or BM25Retriever(
            k1=config.get("retrieval", {}).get("k1", 1.5),
            b=config.get("retrieval", {}).get("b", 0.75),
        )
        self.embedding = build_embedding(config)
        self.retriever = HybridRetriever(
            bm25, self.embedding, alpha=config.get("retrieval", {}).get("alpha", 0.7)
        )
        self.reranker = build_reranker(config)
        self.router = IntentRouter(config)
        self.top_k = config.get("retrieval", {}).get("top_k", 5)
        self.cand_k = config.get("retrieval", {}).get("cand_k", 10)
        self.rerank_threshold = config.get("rerank", {}).get("threshold", 0.5)
        self.price = config.get("price", {"value": "199 元"})
        self._workflow = self._build_workflow()

    # ---- 工作流定义 ----
    def _build_workflow(self):
        wf = Workflow("consult")
        wf.add_node("route", self._route)
        wf.add_node("retrieve", self._retrieve)
        wf.add_node("rerank", self._rerank)
        wf.add_node("generate", self._generate)
        wf.add_node("price", self._price)
        wf.add_node("handoff", self._handoff)
        wf.add_edge("START", "route")
        wf.add_conditional_edges("route", lambda s: s["workflow"])
        wf.add_edge("retrieve", "rerank")
        wf.add_edge("rerank", "generate")
        wf.add_edge("price", "END")
        wf.add_edge("handoff", "END")
        wf.add_edge("generate", "END")
        return wf

    # ---- 节点 ----
    def _route(self, s):
        s["intent"] = self.router.route(s["question"], s.get("history"))
        s["workflow"] = self.router.workflow(s["intent"])
        return s

    def _price(self, s):
        s["answer"] = f"- [来源: 价格工具(mock)] 参考价格：{self.price['value']}（演示用 mock 数据，实际以下单页为准）"
        return s

    def _handoff(self, s):
        s["answer"] = HANDOFF_MSG
        return s

    def _retrieve(self, s):
        s["docs"] = self.retriever.search_union(s["question"], m=self.cand_k)
        return s

    def _rerank(self, s):
        s["docs"] = self.reranker.rerank(s["question"], s["docs"], top_n=self.top_k)
        # 只有交叉编码 rerank 才有可信的相关性分，才做阈值过滤
        if self.reranker.name != "none":
            s["docs"] = [d for d in s["docs"] if d.get("rerank_score", 0) >= self.rerank_threshold]
        return s

    def _generate(self, s):
        evidence = self._format_evidence(s["docs"])
        s["answer"] = self.llm.answer(s["question"], evidence, s.get("history"))
        return s

    def _format_evidence(self, docs):
        return "\n".join(f"- [来源: {d['doc_id']}] {d['content']}" for d in docs)

    def answer(self, question, history=None):
        state = {"question": question, "history": history, "answer": ""}
        state = self._workflow.run(state)
        return state.get("answer", REJECT_MSG)
