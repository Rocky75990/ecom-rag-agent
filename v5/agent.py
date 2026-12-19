# -*- coding: utf-8 -*-
"""
v4 咨询 Agent：在 v3 基础上加「记忆/状态工程化 + 可观测」。

新增能力（相比 v3.6）：
1. 真指代消解：问题里没有商品名（如「那它多重」）时，从会话历史解析「它」指代哪个商品。
2. 跨会话画像：从对话里抽取「预算」等用户属性，存进 user_profile，新会话自动召回。
3. checkpoint：会话消息持久化到 SQLite，可断点恢复。
4. 可观测：每轮记录耗时 / token / 成本（trace），可算单位会话成本。
"""
import os
import re
import time

from db import BM25Retriever
from compress import compress_history_layered, extract_profile_llm
from llm import build_llm
from router import IntentRouter
from hybrid import HybridRetriever
from workflow import Workflow
from recommend import RecommendAgent
from factory import default_factory
from skills import SkillRegistry

HANDOFF_MSG = "已为您转接人工客服，请稍候（将保留当前对话上下文）。"
REJECT_MSG = "抱歉，我目前无法回答这个问题。"

PRODUCTS = ("耳机", "充电宝")
BUDGET_RE = re.compile(r"预算\s*(\d+)")

# 成本估算常量（演示用，非精确计费）
CHARS_PER_TOKEN = 1.5          # 中文约 1.5 字符/token
PRICE_IN = 1.0                 # 输入 ¥/百万 token
PRICE_OUT = 2.0                # 输出 ¥/百万 token


class ConsultAgent:
    def __init__(self, config, db=None, store=None):
        self.config = config
        self.llm = build_llm(config)
        bm25 = db or BM25Retriever(
            k1=config.get("retrieval", {}).get("k1", 1.5),
            b=config.get("retrieval", {}).get("b", 0.75),
        )
        self.factory = default_factory()
        self.embedding = self.factory.build("embedding", config)
        self.retriever = HybridRetriever(
            bm25, self.embedding, alpha=config.get("retrieval", {}).get("alpha", 0.7)
        )
        self.reranker = self.factory.build("rerank", config)
        self.router = IntentRouter(config)
        self.top_k = config.get("retrieval", {}).get("top_k", 5)
        self.cand_k = config.get("retrieval", {}).get("cand_k", 10)
        self.rerank_threshold = config.get("rerank", {}).get("threshold", 0.5)
        self.price = config.get("price", {"value": "199 元"})
        self.store = store or self.factory.build("store", config)
        self.cache = self.factory.build("cache", config)
        self.recommend = RecommendAgent(config)
        self.skills = self._build_skills()
        # 记忆/压缩用的 LLM 配置（与 rerank 共用 DeepSeek）
        rcfg = config.get("rerank", {})
        self.llm_url = rcfg.get("url", "")
        self.llm_key = os.environ.get("LLM_RERANK_API_KEY", "").strip()
        self.llm_model = rcfg.get("model", "deepseek-chat")
        self.max_context_tokens = config.get("memory", {}).get("max_context_tokens", 800)
        self._workflow = self._build_workflow()

    # ---- 工作流定义 ----
    def _build_skills(self):
        """Skill 注册表：意图 -> skill -> workflow 入口节点。"""
        reg = SkillRegistry()
        reg.register("rag", "检索知识库回答商品参数/规格/政策问题", ["spec", "policy", "unknown"], "retrieve")
        reg.register("price", "查询商品价格", ["price"], "price")
        reg.register("recommend", "按品类和用户画像预算推荐商品", ["recommend"], "recommend")
        reg.register("handoff", "投诉/退款/售后转人工", ["complaint"], "handoff")
        return reg

    def tool_list(self):
        """工具列表（可直接给 LLM 做 Function Calling 定义）。"""
        return self.skills.describe()

    def refresh_kb(self):
        """增量索引 + 热更新：只重嵌新增/变化的 chunk（未变化的复用旧向量）。"""
        stats = self.retriever.bm25.refresh()
        if stats.get("changed"):
            changed_ids = stats.get("added_ids", []) + stats.get("updated_ids", [])
            self.retriever.reload(changed_ids=changed_ids)
        return stats

    def _build_workflow(self):
        wf = Workflow("consult")
        wf.add_node("route", self._route)
        wf.add_node("retrieve", self._retrieve)
        wf.add_node("rerank", self._rerank)
        wf.add_node("generate", self._generate)
        wf.add_node("price", self._price)
        wf.add_node("handoff", self._handoff)
        wf.add_node("recommend", self._recommend)
        wf.add_edge("START", "route")
        wf.add_conditional_edges("route", lambda s: s["workflow"])
        wf.add_edge("retrieve", "rerank")
        wf.add_edge("rerank", "generate")
        wf.add_edge("price", "END")
        wf.add_edge("handoff", "END")
        wf.add_edge("recommend", "END")
        wf.add_edge("generate", "END")
        return wf

    # ---- 记忆：指代消解 + 商品跟踪 ----
    def _resolve(self, question, history):
        """解析当前商品，并生成「消歧后的检索 query」。

        1. 当前问题提到商品 → 直接用；
        2. 否则从历史里找最近提到的商品（真指代：「它」-> 上一个商品）；
        3. 把商品名拼进检索 query，帮助 BM25/向量/rerank 消歧。
        """
        product = None
        for p in PRODUCTS:
            if p in question:
                product = p
                break
        if product is None:
            for m in reversed(history or []):
                for p in PRODUCTS:
                    if p in m.get("content", ""):
                        product = p
                        break
                if product:
                    break
        query = question
        if product and product not in question:
            query = f"{product} {question}"
        return query, product

    # ---- 记忆：跨会话画像抽取（LLM 多属性，正则兜底）----
    def _extract_profile(self, question):
        if self.llm_url and self.llm_key:
            try:
                profile = extract_profile_llm(question, self.llm_url, self.llm_key, self.llm_model)
                if profile:
                    return profile
            except Exception:
                pass
        m = BUDGET_RE.search(question)
        return {"预算": f"{m.group(1)} 元以内"} if m else {}

    # ---- 节点 ----
    def _route(self, s):
        s["intent"] = self.router.route(s["question"], s.get("history"))
        skill = self.skills.match_intent(s["intent"])
        if skill is None:
            skill = self.skills.match_intent("unknown")
        s["skill"] = skill.name
        s["workflow"] = skill.entry
        return s

    def _price(self, s):
        msg = f"- [来源: 价格工具(mock)] 参考价格：{self.price['value']}"
        budget = s.get("profile", {}).get("预算")
        if budget:
            msg += f"（在您的预算 {budget}）"
        msg += "（演示用 mock 数据，实际以下单页为准）"
        s["answer"] = msg
        return s

    def _handoff(self, s):
        s["answer"] = HANDOFF_MSG
        return s

    def _recommend(self, s):
        # 多 Agent 之一：委托 RecommendAgent（导购），复用画像做预算过滤
        s["answer"] = self.recommend.run(s["question"], s.get("history"), s.get("profile"))
        return s

    def _retrieve(self, s):
        query = s.get("retrieval_query", s["question"])
        s["docs"] = self.retriever.search_union(query, m=self.cand_k)
        return s

    def _rerank(self, s):
        query = s.get("retrieval_query", s["question"])
        s["docs"] = self.reranker.rerank(query, s["docs"], top_n=self.top_k)
        if self.reranker.name != "none":
            s["docs"] = [d for d in s["docs"] if d.get("rerank_score", 0) >= self.rerank_threshold]
        return s

    def _generate(self, s):
        evidence = self._format_evidence(s["docs"])
        s["answer"] = self.llm.answer(s["question"], evidence, s.get("history"))
        return s

    def _format_evidence(self, docs):
        return "\n".join(f"- [来源: {d['doc_id']}] {d['content']}" for d in docs)

    # ---- 可观测：token/成本估算 ----
    @staticmethod
    def _estimate_tokens(text):
        return len(text or "") / CHARS_PER_TOKEN

    def _trace(self, session_id, state, latency_ms):
        if not session_id:
            return
        evidence = " ".join(d.get("content", "") for d in state.get("docs", []))
        tokens_in = self._estimate_tokens(state["question"]) + self._estimate_tokens(evidence)
        tokens_out = self._estimate_tokens(state.get("answer", ""))
        cost = tokens_in / 1e6 * PRICE_IN + tokens_out / 1e6 * PRICE_OUT
        self.store.add_trace(session_id, "answer", {
            "intent": state.get("intent"),
            "skill": state.get("skill"),
            "product": state.get("current_product"),
            "profile": state.get("profile", {}),
            "latency_ms": round(latency_ms, 1),
            "tokens_in": round(tokens_in),
            "tokens_out": round(tokens_out),
            "cost_yuan": round(cost, 6),
        })

    # ---- 入口 ----
    def answer(self, question, history=None, session_id=None, user_id=None):
        # 答案缓存：单轮无上下文时，重复问题直接命中（省 rerank+生成 的 LLM 调用）
        cacheable = session_id is None and not history
        if cacheable:
            cached = self.cache.get_answer(question)
            if cached:
                return cached

        t0 = time.time()

        # checkpoint：没传 history 时从会话缓存（Redis）恢复
        if history is None and session_id:
            history = self.cache.get_messages(session_id)

        # 上下文压缩：分层压缩（L1 最近轮原文 + L2 摘要 + L3 再摘要）
        history = compress_history_layered(
            history or [], max_tokens=self.max_context_tokens,
            url=self.llm_url, api_key=self.llm_key, model=self.llm_model,
        )

        # 跨会话画像召回
        profile = self.store.get_profile(user_id) if user_id else {}

        # 指代消解
        query, product = self._resolve(question, history)

        state = {
            "question": question,
            "retrieval_query": query,
            "history": history or [],
            "profile": profile,
            "current_product": product,
            "answer": "",
        }
        state = self._workflow.run(state)
        answer = state.get("answer", REJECT_MSG)

        # 可观测 + 持久化
        self._trace(session_id, state, (time.time() - t0) * 1000)
        if session_id:
            self.cache.push_message(session_id, "user", question)
            self.cache.push_message(session_id, "assistant", answer)
        if user_id:
            for k, v in self._extract_profile(question).items():
                self.store.set_profile(user_id, k, v)

        # 答案缓存写入（单轮）
        if cacheable:
            self.cache.set_answer(question, answer)

        return answer

    def run(self, question, history=None, profile=None):
        """统一 Agent 接口（Harness 调度用）。consult 不依赖 profile（跨会话走 user_id）。"""
        return self.answer(question, history)
