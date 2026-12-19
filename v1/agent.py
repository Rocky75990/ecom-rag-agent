# -*- coding: utf-8 -*-
"""
ReAct 咨询 Agent。

循环：思考 + 调用工具 + 观察结果，直到 finish。
v1 有三个工具：search_knowledge / get_price / finish。

get_price 是「工具层」的雏形：价格这类动态事实必须走工具、不靠检索，
对应企业方案里的「数字不出模型」原则。
"""
from db import KnowledgeBase
from llm import build_llm

# 价格是动态事实：v1 用 mock 常量演示，v3 换真实价格 API
PRICE = {"value": "199 元", "source": "价格工具(mock)", "note": "演示用 mock 数据，实际以下单页为准"}


class ConsultAgent:
    def __init__(self, config, db=None, force_mock=False):
        self.config = config
        self.llm = build_llm(config, force_mock=force_mock)
        self.db = db or KnowledgeBase()
        self.max_steps = config.get("max_steps", 5)
        self.top_k = config.get("top_k", 3)
        self.min_score = config.get("min_score", 7)

    def _format_obs(self, results):
        if not results:
            return "检索结果：（无匹配）"
        lines = ["检索结果："]
        for r in results:
            lines.append(f"- [来源: {r['source']}] {r['content']}")
        return "\n".join(lines)

    def _get_price(self):
        return f"- [来源: {PRICE['source']}] 参考价格：{PRICE['value']}（{PRICE['note']}）"

    def answer(self, question, history=None):
        messages = []
        for h in (history or []):
            messages.append(h)
        messages.append({"role": "user", "content": question})

        for _ in range(self.max_steps):
            resp = self.llm.chat(messages)
            action = resp.get("action", {})
            tool = action.get("tool")
            thought = resp.get("thought", "")

            if tool == "finish":
                return action.get("input", "")

            if tool == "search_knowledge":
                results = self.db.search(action.get("input") or question, self.top_k)
                # 置信度阈值：低于阈值的片段视为“无有效证据”，走拒答
                results = [r for r in results if r["score"] >= self.min_score]
                obs = self._format_obs(results)
                messages.append({
                    "role": "assistant",
                    "content": f"thought: {thought}; action: search_knowledge({action.get('input')})",
                })
                messages.append({"role": "user", "content": "Observation: " + obs})
            elif tool == "get_price":
                obs = self._get_price()
                messages.append({
                    "role": "assistant",
                    "content": f"thought: {thought}; action: get_price()",
                })
                messages.append({"role": "user", "content": "Observation: " + obs})
            else:
                messages.append({
                    "role": "user",
                    "content": "Observation: 未知工具，请使用 search_knowledge / get_price / finish",
                })

        return "抱歉，我目前无法回答这个问题。"
