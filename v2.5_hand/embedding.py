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
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        except Exception as e:  # 缺依赖 / 下不到模型
            print(f"{WARN_PREFIX}无法加载本地模型 {model_name}（{type(e).__name__}），本次降级为纯 BM25")
            return NoneEmbedding("local unavailable")
        return LocalEmbedding(model_name, model)

    return NoneEmbedding()
