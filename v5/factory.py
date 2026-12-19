# -*- coding: utf-8 -*-
"""组件工厂：按名字构建可插拔组件，把「构造细节」从 Agent 里解耦出去。

- 注册表（registry）：kind -> builder(config) -> instance；
- Agent 只依赖工厂，不直接 new 具体实现；换实现只改注册 / 配置。

对应可插拔组件：embedding / rerank / cache / store。
"""
from embedding import build_embedding
from rerank import build_reranker
from cache import build_cache
from memory import build_store


class ComponentFactory:
    def __init__(self):
        self._builders = {}

    def register(self, kind, builder):
        self._builders[kind] = builder
        return self

    def build(self, kind, config):
        if kind not in self._builders:
            raise KeyError(f"未注册的组件类型: {kind}")
        return self._builders[kind](config)

    def kinds(self):
        return list(self._builders)


def default_factory():
    f = ComponentFactory()
    f.register("embedding", build_embedding)
    f.register("rerank", build_reranker)
    f.register("cache", build_cache)
    f.register("store", build_store)
    return f
