# -*- coding: utf-8 -*-
"""v5 缓存层：Redis 做「答案缓存 + 会话缓存」，可降级到内存版 Redis（fakeredis）。

分层缓存（LayeredCache）：
- L1：进程内 LRU（命中 0 网络开销，最热的问题直接内存返回）；
- L2：Redis（跨进程共享 + TTL，fakeredis 兜底）。
读取顺序 L1 -> L2，L2 命中会回填 L1；写入同时写 L1 + L2。

降级策略：真实 Redis 连不上时自动切 fakeredis（内存版，API 与真实 redis 完全一致），
Windows 本机没装 Redis 也能跑；换真实 Redis 只改连接串。
"""
import hashlib
import json
from collections import OrderedDict


def build_cache(config):
    cfg = config.get("cache", {})
    provider = cfg.get("provider", "redis")

    if provider == "none":
        backend = MemoryCache()
    elif provider == "redis":
        backend = _try_redis(cfg) or _try_fakeredis() or MemoryCache()
    else:
        backend = MemoryCache()

    if cfg.get("layered", True):
        return LayeredCache(backend, l1_size=cfg.get("l1_size", 256))
    return backend


def _try_redis(cfg):
    try:
        import redis
        url = cfg.get("url", "redis://localhost:6379/0")
        r = redis.from_url(url, socket_connect_timeout=1)
        r.ping()
        return RedisCache(r)
    except Exception:
        return None


def _try_fakeredis():
    try:
        import fakeredis
        return RedisCache(fakeredis.FakeRedis())
    except ImportError:
        return None


class LayeredCache:
    """L1 进程内 LRU + L2 Redis（分层缓存）。"""

    def __init__(self, l2, l1_size=256):
        self.l2 = l2
        self.l1_size = l1_size
        self._l1 = OrderedDict()
        self.name = f"layered({l2.name})"

    def _l1_get(self, question):
        if question in self._l1:
            self._l1.move_to_end(question)
            return self._l1[question]
        return None

    def _l1_set(self, question, answer):
        self._l1[question] = answer
        self._l1.move_to_end(question)
        if len(self._l1) > self.l1_size:
            self._l1.popitem(last=False)

    def get_answer(self, question):
        v = self._l1_get(question)
        if v is not None:
            return v
        v = self.l2.get_answer(question)
        if v is not None:
            self._l1_set(question, v)
        return v

    def set_answer(self, question, answer, ttl=300):
        self._l1_set(question, answer)
        self.l2.set_answer(question, answer, ttl)

    def push_message(self, session_id, role, content):
        self.l2.push_message(session_id, role, content)

    def get_messages(self, session_id, limit=10):
        return self.l2.get_messages(session_id, limit)

    def clear(self):
        self._l1.clear()
        self.l2.clear()


class RedisCache:
    """Redis 后端：答案缓存（string + ttl）+ 会话消息（list）。"""
    name = "redis"

    def __init__(self, client):
        self.r = client

    @staticmethod
    def _ans_key(question):
        return f"ans:{hashlib.md5(question.encode('utf-8')).hexdigest()}"

    def get_answer(self, question):
        v = self.r.get(self._ans_key(question))
        return v.decode("utf-8") if isinstance(v, bytes) else v

    def set_answer(self, question, answer, ttl=300):
        self.r.setex(self._ans_key(question), ttl, answer)

    def push_message(self, session_id, role, content):
        self.r.rpush(f"msg:{session_id}", json.dumps({"role": role, "content": content}, ensure_ascii=False))

    def get_messages(self, session_id, limit=10):
        items = self.r.lrange(f"msg:{session_id}", -limit, -1)
        return [json.loads(x) for x in items]

    def clear(self):
        self.r.flushdb()


class MemoryCache:
    """纯内存兜底（无 Redis 依赖时的最小实现）。"""
    name = "memory"

    def __init__(self):
        self._ans = {}
        self._msg = {}

    def get_answer(self, question):
        return self._ans.get(question)

    def set_answer(self, question, answer, ttl=300):
        self._ans[question] = answer

    def push_message(self, session_id, role, content):
        self._msg.setdefault(session_id, []).append({"role": role, "content": content})

    def get_messages(self, session_id, limit=10):
        return self._msg.get(session_id, [])[-limit:]

    def clear(self):
        self._ans.clear()
        self._msg.clear()
