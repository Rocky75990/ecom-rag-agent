# -*- coding: utf-8 -*-
"""
意图路由：规则层（关键词）→ 大模型层（语义兜底）。

v3.6 关键改动：关键词没命中时，不再直接判 unknown，而是用 LLM 做语义分类兜底，
把「打电话听清说话」「充满电能听多久」这类改写题正确归到 spec/policy。

对应企业方案的「意图路由：规则层 → 小模型层 → 大模型层」——这里先做规则 + 大模型两级。
"""
import json
import os
import re
import urllib.request

RECOMMEND_KW = ("推荐", "导购", "帮我挑", "买哪个", "选哪个", "哪个好", "买什么", "几款", "多少款")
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
    "unknown": "retrieve",
    "recommend": "recommend",
}

INTENT_LABELS = {
    "spec": "商品参数/功能/规格/续航/降噪/重量/充电等咨询",
    "policy": "售后政策/保修/退换货/三包",
    "price": "价格/多少钱/售价",
    "complaint": "投诉/退款/退货/换货（表达不满或想退换）",
    "recommend": "推荐/导购/帮我挑商品",
    "unknown": "以上都不是",
}


def _extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return {}


class IntentRouter:
    def __init__(self, config=None):
        self.config = config or {}
        # LLM 语义分类配置：与 rerank 共用同一个 DeepSeek 判官
        self.llm_key = os.environ.get("LLM_RERANK_API_KEY", "").strip()
        rcfg = self.config.get("rerank", {})
        self.llm_url = rcfg.get("url", "")
        self.llm_model = rcfg.get("model", "deepseek-chat")

    def _llm_available(self):
        return bool(self.llm_key and self.llm_url)

    def _route_text(self, text):
        if any(k in text for k in RECOMMEND_KW):
            return "recommend"
        if any(k in text for k in COMPLAINT_KW):
            return "complaint"
        if any(k in text for k in PRICE_KW):
            return "price"
        if any(k in text for k in POLICY_KW):
            return "policy"
        if any(k in text for k in SPEC_KW):
            return "spec"
        return "unknown"

    def _semantic_classify(self, question, history=None):
        labels = "\n".join(f"- {k}：{v}" for k, v in INTENT_LABELS.items())
        hist = ""
        if history:
            tail = history[-4:]
            hist = "对话历史：\n" + "\n".join(
                f"{h.get('role', '?')}：{h.get('content', '')}" for h in tail
            ) + "\n"
        prompt = (
            "把用户问题分类到以下意图之一：\n" + labels + "\n\n"
            + hist
            + f"用户问题：{question}\n\n"
            + '只输出一个 JSON 对象：{"intent": "spec"}'
        )
        payload = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            self.llm_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.llm_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        intent = parsed.get("intent", "unknown")
        return intent if intent in WORKFLOWS else "unknown"

    def route(self, question, history=None):
        intent = self._route_text(question)
        if intent == "unknown" and history:
            prev_users = [h.get("content", "") for h in history if h.get("role") == "user"]
            if prev_users:
                intent = self._route_text(prev_users[-1])
        if intent == "unknown" and self._llm_available():
            try:
                intent = self._semantic_classify(question, history)
            except Exception:
                intent = "unknown"  # LLM 失败保持 unknown，交给 RAG 兜底
        return intent

    def workflow(self, intent):
        return WORKFLOWS.get(intent, "retrieve")
