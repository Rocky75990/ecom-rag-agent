# -*- coding: utf-8 -*-
"""
LLM 客户端：OpenAI 兼容接口（纯标准库实现）。

未配置 API Key 时自动降级为 MockLLM（确定性兜底），
用于跑通整个 ReAct 循环与评测基线，无需联网、无需花钱。
"""
import json
import os
import re
import urllib.request

SYSTEM_PROMPT = (
    "你是一个电商商品咨询助手。你只能依据工具返回的知识回答，禁止凭空编造。\n"
    "可用工具：\n"
    "- search_knowledge(query: str)：在知识库检索，返回带来源的片段。\n"
    "- get_price()：查询商品价格（动态事实，必须走工具，不靠检索）。\n"
    "- finish(answer: str)：输出最终回答。\n"
    "规则：\n"
    "1. 先调用工具获取信息，再调用 finish 回答。\n"
    "2. 关于价格/多少钱的问题，必须调用 get_price，不要从知识库编价格。\n"
    "3. 最终回答里凡是给出事实，都要标注 [来源: xxx]。\n"
    "4. 检索不到或没有相关信息时，只回答「抱歉，我目前无法回答这个问题。」，不要编造、不要添加任何 [来源]。\n"
    "5. 工具结果会以「Observation: ...」的消息形式返回给你，看到 Observation 后再决定下一步。\n"
    "每次只输出一个 JSON 对象，不要输出其它内容：\n"
    '{"thought": "思考", "action": {"tool": "search_knowledge", "input": "查询词"}}\n'
    '或 {"thought": "思考", "action": {"tool": "get_price"}}\n'
    '或 {"thought": "思考", "action": {"tool": "finish", "input": "最终回答"}}'
)


def _extract_json(text: str):
    """从模型输出里稳健地抠出 JSON；解析失败则降级为「finish 直接回答」。"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        snippet = text[start:end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            pass
    # 模型没按要求返回 JSON（常见于拒答/直接回答），当作最终回答兜底
    return {
        "thought": "",
        "action": {"tool": "finish", "input": text or "抱歉，我目前无法回答这个问题。"},
    }


_PRICE_KEYWORDS = ("多少钱", "价格", "售价", "什么价", "卖多少", "报价")


class MockLLM:
    """无 API Key 时的确定性兜底：价格问题走工具，其余检索一次 -> 直接回答。"""

    def __init__(self):
        self.model = "mock"

    def chat(self, messages):
        last = messages[-1]
        content0 = last.get("content", "")
        if content0.startswith("Observation:"):
            content = content0[len("Observation:"):].strip()  # 去掉前缀，回显干净结果
            if "无匹配" in content:
                # 检索无结果 -> 拒答，不编造
                return {
                    "thought": "知识库无相关信息，拒绝回答",
                    "action": {"tool": "finish", "input": "抱歉，我目前无法回答这个问题。"},
                }
            # 拿到结果后直接结束，回显结果（含 [来源]）
            return {
                "thought": "已拿到结果，直接回答",
                "action": {"tool": "finish", "input": content},
            }
        q = last.get("content", "")
        if any(k in q for k in _PRICE_KEYWORDS):
            return {"thought": "这是价格问题，走价格工具", "action": {"tool": "get_price"}}
        return {"thought": "先检索知识库", "action": {"tool": "search_knowledge", "input": q}}


class OpenAILLM:
    def __init__(self, url, api_key, model):
        self.url = url
        self.api_key = api_key
        self.model = model

    def chat(self, messages):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return _extract_json(content)


def build_llm(config, force_mock=False):
    if force_mock:
        return MockLLM()
    cfg = config.get("llm", {})
    api_key = os.environ.get("LLM_API_KEY", cfg.get("api_key", "")).strip()
    url = os.environ.get("LLM_URL", cfg.get("chat_completions_url", "")).strip()
    model = os.environ.get("LLM_MODEL", cfg.get("model", "deepseek-chat"))
    if api_key and url:
        return OpenAILLM(url, api_key, model)
    return MockLLM()
