# -*- coding: utf-8 -*-
"""
极简状态机：LangGraph 核心思想的最小实现。

LangGraph 在生产里就是干这件事：把 Agent 流程表达成「节点 + 边 + 状态」，
支持条件分支、状态持久化（checkpoint）、重试。这里用 ~40 行实现同样的概念，
生产环境可整体替换为 langgraph 库（概念一一对应）。

- 状态 State：节点之间流动的数据（dict）。
- 节点 node：一个处理步骤，接收 state、返回新 state。
- 边 edge：控制流；条件边是个函数 state -> 下一个节点名。
"""


class Workflow:
    def __init__(self, name=""):
        self.name = name
        self._nodes = {}
        self._edges = {}

    def add_node(self, name, fn):
        self._nodes[name] = fn

    def add_edge(self, src, dst):
        self._edges[src] = dst

    def add_conditional_edges(self, src, fn):
        self._edges[src] = fn

    def run(self, state):
        current = self._edges.get("START", "END")
        guard = 0
        while current != "END":
            guard += 1
            if guard > 100:
                raise RuntimeError("工作流疑似死循环")
            fn = self._nodes.get(current)
            if fn is None:
                raise RuntimeError(f"未定义的节点: {current}")
            state = fn(state)
            nxt = self._edges.get(current, "END")
            current = nxt(state) if callable(nxt) else nxt
        return state
