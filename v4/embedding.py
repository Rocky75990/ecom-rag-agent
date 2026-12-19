# -*- coding: utf-8 -*-
"""Embedding 提供器（可插拔，缺配置时优雅降级）。

三种 provider（config.embedding.provider）：
- none ：不使用向量（纯 BM25），零依赖，离线可跑。
- local：本地 sentence-transformers 模型（需 pip install sentence-transformers）。
- api  ：OpenAI 兼容的 /embeddings 接口（需 url + key）。

降级规则：provider 配了 api/local 但缺 url、缺 key、或缺依赖时，
打印一行警告并回退 NoneEmbedding，绝不让整个评测因 401 / ImportError 中断。
实际生效的 provider 通过对象的 .name 暴露，评测输出里会打印。
"""
import json
import os
import urllib.request

WARN_PREFIX = "[embedding] 警告："


class NoneEmbedding:
    """不使用向量。name 以 "none" 开头，hybrid 据此判定走纯 BM25。"""

    def __init__(self, reason=""):
        self.name = "none" if not reason else f"none (fallback: {reason})"

    def embed(self, texts):
        return None


class APIEmbedding:
    def __init__(self, url, api_key, model):
        self.url, self.api_key, self.model = url, api_key, model
        self.name = f"api:{model}"

    def embed(self, texts):
        payload = {"model": self.model, "input": texts}
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [d["embedding"] for d in data["data"]]


class LocalEmbedding:
    def __init__(self, model_name, model):
        self.model_name = model_name
        self._model = model
        self.name = f"local:{model_name}"

    def embed(self, texts):
        return self._model.encode(texts, normalize_embeddings=True).tolist()


def build_embedding(config):
    cfg = config.get("embedding", {})
    provider = cfg.get("provider", "none")

    if provider == "api":
        key = os.environ.get("LLM_EMBEDDING_API_KEY", cfg.get("api_key", "")).strip()
        url = os.environ.get("LLM_EMBEDDING_URL", cfg.get("url", "")).strip()
        model = cfg.get("model", "text-embedding-3-small")
        if not key or not url:
            missing = "key" if not key else "url"
            print(f"{WARN_PREFIX}provider=api 但缺少 {missing}，本次降级为纯 BM25（无向量）")
            return NoneEmbedding(f"api {missing} missing")
        return APIEmbedding(url, key, model)

    if provider == "local":
        model_name = cfg.get("model", "shibing624/text2vec-base-chinese")
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 本地加载不联网，避免国内访问 huggingface.co 超时
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        except Exception as e:  # 缺依赖 / 下不到模型
            print(f"{WARN_PREFIX}无法加载本地模型 {model_name}（{type(e).__name__}），本次降级为纯 BM25")
            return NoneEmbedding("local unavailable")
        return LocalEmbedding(model_name, model)

    return NoneEmbedding()
