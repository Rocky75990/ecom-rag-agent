# -*- coding: utf-8 -*-
"""
意图路由：规则版（关键词 -> 意图 -> 工作流）。

v3 关键改动：关键词没命中时不再直接「拒答」，而是返回 unknown -> rag，
把「答还是拒」交给检索 + rerank 去判断。这样「充满电一次能听多久」这类
改写问题（字面没有「续航」）才有机会被语义检索接住。

多轮跟随问题（如「那第 8 到 15 天呢」）缺关键词时，结合上一轮用户消息推断意图。
"""

PRICE_KW = ("多少钱", "价格", "售价", "什么价", "卖多少", "报价")
COMPLAINT_KW = ("我要退", "我要退款", "我要退货", "我要换", "投诉", "退款", "退货",
                "差评", "维权", "不想要")
POLICY_KW = ("保修期", "保修多久", "质保", "三包", "退换", "售后", "政策",
             "能退", "能换", "能修", "退吗", "换吗", "修吗")
SPEC_KW = ("蓝牙", "续航", "降噪", "重量", "多重", "充电", "电池", "距离", "编码",
           "单元", "型号", "品名", "参数", "规格", "包装", "耳塞", "说明书", "保修卡",
           "连接", "配对", "防水", "充电线", "通话")

# intent -> workflow
WORKFLOWS = {
    "spec": "retrieve",
    "policy": "retrieve",
    "price": "price",
    "complaint": "handoff",
    "unknown": "retrieve",   # 未识别 -> 交给 RAG（retrieve 节点），让检索/rerank 决定答还是拒
}


class IntentRouter:
    def _route_text(self, text):
        if any(k in text for k in COMPLAINT_KW):
            return "complaint"
        if any(k in text for k in PRICE_KW):
            return "price"
        if any(k in text for k in POLICY_KW):
            return "policy"
        if any(k in text for k in SPEC_KW):
            return "spec"
        return "unknown"

    def route(self, question, history=None):
        intent = self._route_text(question)
        if intent == "unknown" and history:
            prev_users = [h.get("content", "") for h in history if h.get("role") == "user"]
            if prev_users:
                intent = self._route_text(prev_users[-1])
        return intent

    def workflow(self, intent):
        return WORKFLOWS.get(intent, "retrieve")
