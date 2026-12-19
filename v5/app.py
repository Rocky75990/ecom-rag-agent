# -*- coding: utf-8 -*-
"""v5 服务化：FastAPI 把 ConsultAgent 包成 HTTP 服务。

接口：
  GET  /health        健康检查
  POST /chat          问答（一次性返回）
  POST /chat/stream   问答（SSE 流式输出）

安全：
  - 可选 API Key：设置环境变量 API_KEY 后，请求需带 X-API-Key；
  - 限流：滑动窗口，默认 60 次/分钟（环境变量 RATE_LIMIT_RPM）。
"""
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from env import load_env
load_env()

from agent import ConsultAgent  # noqa: E402

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
agent = ConsultAgent(config)

API_KEY = os.environ.get("API_KEY", "").strip()
RATE_LIMIT_RPM = int(os.environ.get("RATE_LIMIT_RPM", "60"))


class RateLimiter:
    """滑动窗口限流：每个 key 每分钟最多 rpm 次。"""

    def __init__(self, rpm):
        self.rpm = rpm
        self._hits = defaultdict(list)
        self._lock = threading.Lock()

    def allow(self, key):
        now = time.time()
        with self._lock:
            arr = self._hits[key]
            arr[:] = [t for t in arr if now - t < 60.0]
            if len(arr) >= self.rpm:
                return False
            arr.append(now)
            return True


limiter = RateLimiter(RATE_LIMIT_RPM)
app = FastAPI(title="电商商品咨询 Agent", version="v5")


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    history: Optional[list] = None


def _check(request: Request):
    """鉴权（可选）+ 限流；返回限流 key。"""
    if API_KEY and request.headers.get("X-API-Key", "") != API_KEY:
        raise HTTPException(status_code=401, detail="invalid api key")
    key = request.headers.get("X-API-Key") or (
        request.client.host if request.client else "anonymous"
    )
    if not limiter.allow(key):
        raise HTTPException(status_code=429, detail="rate limit exceeded")
    return key


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding": agent.embedding.name,
        "reranker": agent.reranker.name,
        "cache": agent.cache.name,
    }


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    _check(request)
    ans = agent.answer(
        req.question, history=req.history, session_id=req.session_id, user_id=req.user_id
    )
    return {"answer": ans}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    _check(request)

    def gen():
        yield 'data: {"status": "thinking"}\n\n'
        ans = agent.answer(
            req.question, history=req.history, session_id=req.session_id, user_id=req.user_id
        )
        step = 8
        for i in range(0, len(ans), step):
            delta = ans[i:i + step]
            yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
