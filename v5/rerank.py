# -*- coding: utf-8 -*-
"""
rerank：对混合检索候选做第二段排序。

三种 provider：
- none：不重排（直接按 hybrid 顺序截断）。
- api ：交叉编码 bge-reranker（SiliconFlow，快但不懂口语化改写）。
- llm ：用大模型当判官（DeepSeek，懂口语化，突破 bge 的天花板）。← v3.5 默认
"""
import json
import os
import re
import urllib.request


def _extract_json(text):
    """稳健地抠出 JSON；失败返回空 dict。"""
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


class NoneReranker:
    name = "none"

    def rerank(self, query, docs, top_n=5):
        return docs[:top_n]


class APIReranker:
    """bge-reranker（保留作对比/降级）。"""

    def __init__(self, url, api_key, model):
        self.url, self.api_key, self.model = url, api_key, model
        self.name = f"rerank:{model}"

    def rerank(self, query, docs, top_n=5):
        if not docs:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": [d["content"] for d in docs],
            "top_n": min(top_n, len(docs)),
            "return_documents": False,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = []
        for r in data.get("results", []):
            d = dict(docs[r["index"]])
            d["rerank_score"] = r["relevance_score"]
            out.append(d)
        out.sort(key=lambda x: -x["rerank_score"])
        return out


class LLMReranker:
    """用大模型当判官：一次调用给所有候选逐段打分（0~1）。"""

    def __init__(self, url, api_key, model):
        self.url, self.api_key, self.model = url, api_key, model
        self.name = f"llm-rerank:{model}"

    def rerank(self, query, docs, top_n=5):
        if not docs:
            return []
        doc_list = "\n".join(f"[{i}] {d['content']}" for i, d in enumerate(docs))
        prompt = (
            "你是相关性判官。判断每段文档是否回答了用户问题，逐段打 0~1 分。\n"
            "打分标准：\n"
            "- 语义上确实回答了用户想问的问题（哪怕措辞不同）：0.6~1.0\n"
            "- 同一话题/沾边，但没回答到用户想问的具体点：0.1~0.4\n"
            "- 完全无关：0.0\n"
            "注意：不要只做字面匹配，要看语义。\n"
            f"用户问题：{query}\n\n"
            f"文档列表：\n{doc_list}\n\n"
            "只输出一个 JSON 对象，不要输出其它内容：\n"
            '{"scores": [{"index": 0, "score": 0.95, "reason": "一句话理由"}, ...]}'
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        score_map = {}
        for item in parsed.get("scores", []):
            try:
                score_map[int(item["index"])] = float(item["score"])
            except (KeyError, TypeError, ValueError):
                continue
        out = []
        for i, d in enumerate(docs):
            dd = dict(d)
            dd["rerank_score"] = score_map.get(i, 0.0)
            out.append(dd)
        out.sort(key=lambda x: -x["rerank_score"])
        return out[:top_n]


def build_reranker(config):
    cfg = config.get("rerank", {})
    provider = cfg.get("provider", "none")

    if provider == "llm":
        key = os.environ.get("LLM_RERANK_API_KEY", cfg.get("api_key", "")).strip()
        url = cfg.get("url", "")
        model = cfg.get("model", "deepseek-chat")
        if not key or not url:
            print("[rerank] 警告：provider=llm 但缺 key/url，降级为 none（无 rerank）")
            return NoneReranker()
        return LLMReranker(url, key, model)

    if provider == "api":
        key = os.environ.get("LLM_EMBEDDING_API_KEY", cfg.get("api_key", "")).strip()
        url = cfg.get("url", "https://api.siliconflow.cn/v1/rerank")
        model = cfg.get("model", "BAAI/bge-reranker-v2-m3")
        if not key or not url:
            print("[rerank] 警告：provider=api 但缺 key，降级为 none（无 rerank）")
            return NoneReranker()
        return APIReranker(url, key, model)

    return NoneReranker()
