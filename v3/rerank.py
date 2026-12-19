# -*- coding: utf-8 -*-
"""
交叉编码 rerank：对混合检索的候选做第二段精确排序。

为什么需要：BM25 + 向量余弦只能做「召回」，判断不了「这段到底有没有回答到问题」。
交叉编码（cross-encoder）把 query 和每个候选拼在一起打分，能给出更准的相关性判断，
从而区分「续航(0.92)」和「充电时长(0.60)」这类语义相邻但答案不同的片段。

provider 与 embedding 共用同一个 SiliconFlow key（都在 .env 的 LLM_EMBEDDING_API_KEY）。
"""
import json
import os
import urllib.request


class NoneReranker:
    name = "none"

    def rerank(self, query, docs, top_n=5):
        # 无 rerank 时按原顺序截断（不改变顺序，也不做阈值过滤）
        return docs[:top_n]


class APIReranker:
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


def build_reranker(config):
    cfg = config.get("rerank", {})
    if cfg.get("provider", "none") == "api":
        key = os.environ.get("LLM_EMBEDDING_API_KEY", cfg.get("api_key", "")).strip()
        url = cfg.get("url", "https://api.siliconflow.cn/v1/rerank")
        model = cfg.get("model", "BAAI/bge-reranker-v2-m3")
        return APIReranker(url, key, model)
    return NoneReranker()
