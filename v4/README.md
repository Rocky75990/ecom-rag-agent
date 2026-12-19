# v4 · 记忆/状态工程化 + 可观测成本

> 在 v3.6 基础上加「记忆」和「可观测」。一句话：v3.6 只能看懂「当前这一句」，
> v4 能记住「对话上下文」和「跨会话的用户」，并记录每次回答的成本。

## 相比 v3.6 新增了 4 个能力

| 能力 | 记忆类型 | 实现 | 演示 |
|---|---|---|---|
| 真指代消解 | 短时记忆 | 从对话历史解析「它/那」指代哪个商品 | 「那它多重」随上下文答 4.3g 或 203.4g |
| 跨会话画像 | 长时记忆 | 抽取「预算」等属性存 `user_profile` | 会话1 说预算，会话2 自动召回 |
| checkpoint | 持久化 | 会话消息存 `messages`，可断点恢复 | `get_history(session_id)` |
| 可观测 | trace | 每轮记录耗时/token/成本 | 算单位会话成本 |

## 新增文件

```
v4/
  memory.py       # SessionStore：messages + user_profile + traces 三张表
  compress.py     # 上下文压缩 + LLM 语义画像抽取
  demo_memory.py  # 记忆/可观测演示脚本
  demo_compress.py# 压缩 + 画像演示脚本
  agent.py        # 加了 _resolve(指代) + _extract_profile(画像) + _trace(观测) + 压缩
```

## 评测结果

```
向量检索：local:BAAI/bge-m3 | rerank：llm-rerank:deepseek-chat
检索：recall@5 = 0.949 | MRR = 0.842
意图：82/82 = 100%
回答：82/82 = 100%（规格 66、政策 8、价格 5、投诉 3 全过）
```

## 核心演示（demo_memory.py）

```bash
python demo_memory.py
```

关键输出：

```
① 跨会话：会话1「我预算 200 以内」→ 画像 {'预算': '200 元以内'}
         会话2「这款耳机多少钱」→ 199 元（在您的预算 200 元以内）

② 真指代：「那它多重」
   耳机上下文   → 单只重量：约 4.3g
   充电宝上下文 → 净重：203.4g        ← 同一句，不同上下文不同答案

③ 可观测：intent / product / profile / latency / tokens / cost
```

## 设计要点

1. **真指代是「短时记忆」的最小可用形态**：`_resolve()` 先看当前问题有没有商品名，没有就从历史倒着找最近提到的商品，把商品名拼进检索 query 消歧。

2. **跨会话是「长时记忆」的最小可用形态**：`_extract_profile()` 用正则抽「预算」，存进 `user_profile`（按 user_id 隔离），新会话 `get_profile()` 召回，价格节点据此说「在您的预算内」。

3. **checkpoint 是状态持久化**：会话消息落 SQLite，`answer()` 没传 history 时自动从 store 恢复。

4. **可观测是成本闭环**：trace 记每轮 intent/product/latency/tokens/cost，为「单位会话成本」打底（对应 03 文档的成本效率维度）。

## 深化：上下文压缩 + 语义画像（两个方向）

| 方向 | 实现 | 效果 |
|---|---|---|
| 上下文压缩 | `compress_history()`：超 token 预算时把旧轮次交给 LLM 摘要，保留最近轮原文 | 14 轮长对话 → 1 条摘要 + 最近 2 轮 |
| 语义画像 | `extract_profile_llm()`：LLM 抽多属性（预算/偏好/场景/设备/颜色） | 「健身+预算500+红色+跑步」→ 4 个画像字段 |

演示：`python demo_compress.py`

## 怎么跑

```bash
uv run python eval/run.py       # 82 条评测（依赖装好后）
uv run python demo_memory.py    # 记忆/观测演示
```

依赖：同 v3.6（sentence-transformers + torch CPU + DeepSeek API）。

## 下一步

记忆/状态的「短时（指代+压缩）/ 长时（画像）/ 持久化（checkpoint）/ 观测（trace）」已齐。可继续：
- **v5**：Harness 雏形 + 多 Agent（上 LangGraph，对齐 Harness 底座）；
- 或 **模块二/三**：自媒体图文 DAG、直播切片 DAG（多模态，反哺咨询）。
