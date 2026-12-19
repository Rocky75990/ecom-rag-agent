# -*- coding: utf-8 -*-
"""Streamlit 前端：让 RAG-Agent 可交互。

运行：streamlit run streamlit_app.py
（会自动打开浏览器；侧边栏展示 Skill 工具 + 商品目录，回答下方标注命中的意图/skill）
"""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

from env import load_env  # noqa: E402
load_env()


@st.cache_resource
def get_agent():
    from agent import ConsultAgent
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    return ConsultAgent(config)


st.set_page_config(page_title="电商咨询 RAG-Agent", page_icon="🛍️", layout="wide")

st.title("🛍️ 电商商品咨询 RAG-Agent")
st.caption("自研 RAG + Agent · 规格/政策/价格/投诉/推荐 · 证据式回答（无据拒答）")

agent = get_agent()

# ---- 侧边栏：能力 + 目录 + 会话 ----
with st.sidebar:
    st.header("① Skill 工具")
    for t in agent.tool_list():
        st.markdown(f"- **{t['name']}**：{t['description']}")

    st.divider()
    st.header("② 商品目录")
    for p in agent.config.get("catalog", []):
        st.markdown(f"- {p['name']}（¥{p['price']}）")

    st.divider()
    st.header("③ 会话")
    if "session_id" not in st.session_state:
        st.session_state.session_id = "web-demo"
    st.caption(f"会话 ID：`{st.session_state.session_id}`")
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = f"web-demo-{len(st.session_state.messages)}"
        st.rerun()

# ---- 会话状态 ----
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- 历史消息 ----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            st.caption(msg["meta"])

# ---- 输入 ----
if q := st.chat_input("问点什么，比如「耳机续航多久」或「帮我推荐个耳机」"):
    st.session_state.messages.append({"role": "user", "content": q})

    ans = agent.answer(q, session_id=st.session_state.session_id)

    # 读取最近一次 trace 的意图/skill/商品
    meta = ""
    traces = agent.store.traces(st.session_state.session_id)
    if traces:
        m = json.loads(traces[-1]["meta"])
        meta = f"意图：{m.get('intent')} ｜ 命中 skill：{m.get('skill')} ｜ 商品：{m.get('product') or '-'} ｜ 耗时 {m.get('latency_ms')}ms"

    st.session_state.messages.append({"role": "assistant", "content": ans, "meta": meta})
    st.rerun()
