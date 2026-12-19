# -*- coding: utf-8 -*-
"""
v2 LLM 客户端：只负责「根据证据生成回答」。

意图路由和工具调用已经交给 router / agent 处理，
所以这里比 v1 简单：不需要工具调用的 JSON 循环，只需根据证据生成回答。
未配置 API Key 时用 MockLLM（直接回显证据），离线可跑。
"""
import json
import os
import urllib.request

SYSTEM_PROMPT = (
    "你是电商商品咨询助手。请只根据下面提供的证据回答用户问题，禁止编造。\n"
    "规则：\n"
    "1. 回答必须基于证据，给出事实时标注 [来源: xxx]。\n"
    "2. 证据不足以回答时，直接说「抱歉，我目前无法回答这个问题。」\n"
    "3. 简洁、准确，不要编造数字或承诺。"
)


class MockLLM:
    """无 API Key 时的确定性兜底：直接回显证据（证据里已带 [来源]）。"""

    def __init__(self):
        self.model = "mock"

    def answer(self, question, evidence, history=None):
        if not evidence:
            return "抱歉，我目前无法回答这个问题。"
        return evidence


class OpenAILLM:
    def __init__(self, url, api_key, model):
        self.url, self.api_key, self.model = url, api_key, model

    def answer(self, question, evidence, history=None):
        if not evidence:
            return "抱歉，我目前无法回答这个问题。"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for h in (history or []):
            messages.append(h)
        messages.append({
            "role": "user",
            "content": f"证据：\n{evidence}\n\n用户问题：{question}",
        })
        payload = {"model": self.model, "messages": messages, "temperature": 0.0}
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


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
