# -*- coding: utf-8 -*-
"""推荐/导购 Agent：基于商品目录 + 用户画像做推荐（v5 多 Agent 之一）。"""
import re

# 「有几款 / 有哪些」这类列表/数量类问题，不返回单个推荐，而是返回该品类的全部商品
LIST_KW = ("几款", "几件", "几个", "哪些", "都有", "都有什么", "列表", "清单", "现在有", "多少款")


class RecommendAgent:
    name = "recommend"

    def __init__(self, config):
        self.catalog = config.get("catalog", [])

    def run(self, question, history=None, profile=None):
        profile = profile or {}
        # 1) 判断品类（耳机 / 充电宝）
        category = None
        for c in ("耳机", "充电宝"):
            if c in question:
                category = c
                break
        picks = [p for p in self.catalog if category is None or p["category"] == category]
        if not picks:
            return "抱歉，暂时没有匹配的商品可以推荐。"

        # 1.5) 列表/数量类问题 → 返回该品类的全部商品（不挑单个推荐）
        if any(k in question for k in LIST_KW):
            names = "、".join(p["name"] for p in picks)
            return f"- [来源: 推荐Agent] 目前共有 {len(picks)} 款{category or '商品'}：{names}"

        # 2) 按画像预算过滤（复用 v4 的跨会话画像）
        budget = profile.get("预算", "")
        if budget:
            m = re.search(r"(\d+)", budget)
            if m:
                cap = int(m.group(1))
                within = [p for p in picks if p["price"] <= cap]
                if within:
                    picks = within

        best = picks[0]
        tags = "、".join(best.get("tags", []))
        note = f"，在您的预算 {budget}" if budget else ""
        return f"- [来源: 推荐Agent] 推荐：{best['name']}（参考价 {best['price']} 元{note}），特点：{tags}"
