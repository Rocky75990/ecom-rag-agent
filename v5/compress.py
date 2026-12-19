# -*- coding: utf-8 -*-
"""上下文压缩 + 语义画像抽取（v4 深化）。

- compress_history：长对话超 token 预算时，把旧轮次交给 LLM 摘要，保留最近轮次原文。
- extract_profile_llm：用 LLM 从用户一句话里抽多属性画像（预算/偏好/场景/设备等），
  替换 v4 早期只用正则抽「预算」的简化版。
"""
import json
import re
import urllib.request

CHARS_PER_TOKEN = 1.5


def estimate_tokens(text):
    return len(text or "") / CHARS_PER_TOKEN


def _extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1:
        try:
            return json.loads(text[s:e + 1])
        except json.JSONDecodeError:
            pass
    return {}


def llm_chat(url, api_key, model, prompt):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def compress_history(history, max_tokens=800, url=None, api_key=None, model=None, keep_last=3):
    """history: [{role, content}]。超预算则摘要旧轮次，返回新的 history 列表。

    - 预算内：原样返回；
    - 超预算且无 LLM：只保留最近 keep_last 轮（退化）；
    - 超预算且有 LLM：旧轮次 -> 摘要 system 消息 + 最近 keep_last 轮原文。
    """
    if not history:
        return []
    total = sum(estimate_tokens(m.get("content", "")) for m in history)
    if total <= max_tokens:
        return history

    recent = history[-keep_last:]
    old = history[:-keep_last]
    if not old or not (url and api_key):
        return recent

    text = "\n".join(f"{m.get('role', '?')}: {m.get('content', '')}" for m in old)
    prompt = (
        "把以下对话摘要成一段简短上下文，保留关键事实（商品、价格、预算、偏好、用户诉求等）：\n\n"
        + text
        + "\n\n只输出摘要文本，不要输出其它内容。"
    )
    summary = llm_chat(url, api_key, model, prompt)
    return [{"role": "system", "content": f"（早前对话摘要）{summary}"}] + recent


def _total_tokens(history):
    return sum(estimate_tokens(m.get("content", "")) for m in history)


def _summarize_messages(messages, url, api_key, model):
    text = "\n".join(f"{m.get('role', '?')}: {m.get('content', '')}" for m in messages)
    prompt = (
        "把以下对话摘要成一段简短上下文，保留关键事实（商品、价格、预算、偏好、用户诉求等）：\n\n"
        + text
        + "\n\n只输出摘要文本，不要输出其它内容。"
    )
    return llm_chat(url, api_key, model, prompt)


def compress_history_layered(history, max_tokens=800, url=None, api_key=None, model=None, keep_last=3):
    """分层上下文压缩：

    L1：最近 keep_last 轮原文（短期记忆，保真）；
    L2：更早轮次 -> LLM 摘要（中期记忆，压缩）；
    L3：若仍超预算 -> 对 L2 摘要再摘要（层级压缩），最多压 1 层；
    兜底：仍超预算 -> 只保留最近轮原文。
    """
    if not history:
        return []
    if _total_tokens(history) <= max_tokens:
        return history

    recent = history[-keep_last:]
    old = history[:-keep_last]
    if not old or not (url and api_key):
        return recent

    # L2：旧轮次摘要
    summary = _summarize_messages(old, url, api_key, model)
    result = [{"role": "system", "content": f"（早前对话摘要·L2）{summary}"}] + recent
    if _total_tokens(result) <= max_tokens:
        return result

    # L3：对摘要再摘要（层级压缩）
    summary2 = _summarize_messages(
        [{"role": "system", "content": summary}], url, api_key, model
    )
    result = [{"role": "system", "content": f"（早前对话摘要·L3）{summary2}"}] + recent
    if _total_tokens(result) <= max_tokens:
        return result

    # 兜底：只保留最近轮
    return recent


def extract_profile_llm(question, url, api_key, model):
    """LLM 抽取用户画像（预算/偏好/场景/设备等），返回 {key: value}。"""
    prompt = (
        "从用户这句话里抽取可长期记住的用户画像信息（如预算、偏好、场景、设备、颜色偏好等）。\n"
        "没有可记的就输出 {}。key 用简短中文，value 简洁。\n"
        f"用户：{question}\n"
        '只输出一个 JSON 对象，例如 {"预算": "500 元以内", "偏好": "健身"}'
    )
    content = llm_chat(url, api_key, model, prompt)
    return _extract_json(content)
