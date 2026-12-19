# -*- coding: utf-8 -*-
"""Skill（工具）注册表 + 路由（工具调用层）。

- 每个 skill = 一个可调用的「工具」：name / description / intents / entry（workflow 入口节点）；
- 路由：意图 -> skill -> workflow 入口节点；
- 工具列表（describe）可直接给 LLM 做 Function Calling 的工具定义。
"""


class Skill:
    def __init__(self, name, description, intents, entry, handler=None):
        self.name = name
        self.description = description
        self.intents = set(intents)
        self.entry = entry
        self.handler = handler

    def to_dict(self):
        return {"name": self.name, "description": self.description, "intents": sorted(self.intents)}


class SkillRegistry:
    def __init__(self):
        self._skills = {}

    def register(self, name, description, intents, entry, handler=None):
        self._skills[name] = Skill(name, description, intents, entry, handler)
        return self

    def names(self):
        return list(self._skills)

    def describe(self):
        """工具列表（给 LLM 的 Function Calling 定义）。"""
        return [s.to_dict() for s in self._skills.values()]

    def match_intent(self, intent):
        for s in self._skills.values():
            if intent in s.intents:
                return s
        return None

    def call(self, name, state):
        """工具调用：按名字执行对应 handler（state -> state）。"""
        s = self._skills.get(name)
        if s is None:
            raise KeyError(f"未注册的 skill: {name}")
        if s.handler is None:
            raise NotImplementedError(f"skill {name} 未绑定 handler")
        return s.handler(state)
