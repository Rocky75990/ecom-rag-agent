# -*- coding: utf-8 -*-
"""Harness（深化版）：多 Agent 注册 + LangGraph 调度 + 原生 checkpoint + 热插拔。

相比 v5 基础版新增：
1. 原生 checkpoint：LangGraph 的 SqliteSaver 按 thread_id 持久化对话状态，可断点恢复。
2. Agent 热插拔：register / unregister 在运行期增删 Agent 并重建图。
"""
import itertools
import sqlite3
import time
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver


def merge_messages(existing, new):
    """messages 字段的 reducer：把每次 invoke 新增的消息追加到历史。"""
    existing = list(existing or [])
    if isinstance(new, list):
        return existing + new
    return existing + [new]


class HarnessState(TypedDict, total=False):
    messages: Annotated[list, merge_messages]
    profile: dict
    intent: str
    agent: str
    answer: str


class Harness:
    def __init__(self, agents=None, router=None, store=None, checkpoint_path=None):
        self.agents = agents or {}
        self.router = router
        self.store = store
        self._counter = itertools.count()
        self._conn = None
        self.checkpointer = None
        if checkpoint_path:
            self._conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
            self.checkpointer = SqliteSaver(self._conn)
        self.rebuild()

    # ---- 图构建 + 热插拔 ----
    def _build(self):
        g = StateGraph(HarnessState)
        g.add_node("route", self._route)
        for name in self.agents:
            g.add_node(name, self._make_node(name))
        g.add_edge(START, "route")
        g.add_conditional_edges("route", lambda s: s["agent"], {name: name for name in self.agents})
        for name in self.agents:
            g.add_edge(name, END)
        return g

    def rebuild(self):
        self.graph = self._build().compile(checkpointer=self.checkpointer)

    def register(self, name, agent):
        self.agents[name] = agent
        self.rebuild()

    def unregister(self, name):
        self.agents.pop(name, None)
        self.rebuild()

    # ---- 节点（返回部分状态，LangGraph 负责合并）----
    def _route(self, s):
        msgs = s.get("messages", [])
        question = msgs[-1]["content"] if msgs else ""
        history = msgs[:-1]
        intent = self.router.route(question, history)
        return {"intent": intent, "agent": "recommend" if intent == "recommend" else "consult"}

    def _make_node(self, name):
        def node(s):
            msgs = s.get("messages", [])
            question = msgs[-1]["content"] if msgs else ""
            history = msgs[:-1]
            answer = self.agents[name].run(question, history, s.get("profile"))
            return {"answer": answer, "messages": [{"role": "assistant", "content": answer}]}
        return node

    # ---- 运行 + 恢复 ----
    def run(self, question, history=None, profile=None, session_id=None):
        t0 = time.time()
        # session_id 稳定 -> 同一 thread 累积；无 session_id -> 每次独立（评测用）
        thread_id = session_id or f"ephemeral_{next(self._counter)}"
        config = {"configurable": {"thread_id": thread_id}}
        messages = list(history or []) + [{"role": "user", "content": question}]
        state = self.graph.invoke(
            {"messages": messages, "profile": profile or {}}, config=config
        )
        answer = state.get("answer", "")
        if self.store and session_id:
            self.store.add_trace(session_id, state.get("agent", "?"), {
                "intent": state.get("intent"),
                "latency_ms": round((time.time() - t0) * 1000, 1),
            })
        return answer

    def state(self, session_id="default"):
        """checkpoint 恢复：返回某 thread 的完整对话状态。"""
        snap = self.graph.get_state({"configurable": {"thread_id": session_id}})
        return snap.values if snap else {}

    def close(self):
        if self._conn:
            self._conn.close()
