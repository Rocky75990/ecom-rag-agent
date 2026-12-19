# v3 · 显式状态机 + 混合检索 + 交叉编码 rerank

> 在 v2.5 基础上加三样：① 路由「未识别 → 交给 RAG」（修掉关键词路由拦改写的问题）；② 显式状态机（workflow.py，LangGraph 的最小实现）；③ 交叉编码 rerank（bge-reranker）。

## 相比 v2.5 改了什么

| 维度 | v2.5 | v3 |
|---|---|---|
| 路由 | 未命中关键词 → 直接拒答 | 未命中 → `unknown` → 交给 RAG，让检索/rerank 决定答还是拒 |
| 工作流 | 硬编码 if/else 分派 | **显式状态机**（节点/边/条件边，workflow.py） |
| 检索后 | 直接用 hybrid 结果 | 加**交叉编码 rerank**（对 top-10 候选重排 + 阈值过滤） |

## 目录结构（新增部分）

```
v3/
  workflow.py          # 极简状态机（LangGraph 概念的最小实现，可整体替换为 langgraph）
  rerank.py            # 交叉编码 rerank（none / api），复用 SiliconFlow key
  ...（其余继承 v2.5）
```

## 怎么跑

```bash
uv run python eval/run.py            # 58 条评测（检索 / 意图 / 回答 三者分开评）
uv run python eval/semantic_demo.py  # BM25 vs 混合 对照
```

密钥在 `.env`（`LLM_EMBEDDING_API_KEY`，embedding 和 rerank 共用同一个 SiliconFlow key）。

## 状态机（对齐 Harness 底座）

```
START → route ──条件──> price | handoff | retrieve
                        retrieve → rerank → generate → END
```

- `route` 节点输出 `workflow`，条件边据此选下一个节点；
- `retrieve` 用混合检索取候选，`rerank` 用交叉编码重排 + 阈值过滤，`generate` 生成回答；
- `workflow.py` 的 `State`/`add_node`/`add_edge`/`add_conditional_edges` 与 langgraph 的 `StateGraph` 一一对应，生产环境可无缝换库。

## 评测结果（诚实记录）

```
向量检索：api:BAAI/bge-large-zh-v1.5 | rerank：rerank:BAAI/bge-reranker-v2-m3
检索：recall@5 = 0.966 | MRR = 0.844
意图路由：50/58 = 86.2%
回答：51/58 = 87.9%（价格/投诉/未识别 100%，规格 84%，政策 83%）
```

## 一个重要的发现（模型天花板）

剩下没过的 7 条，全是**口语化/术语改写**类，且两个模型都对它们失效：

- 「用的什么发声单元」→ 正确文档「单元：10mm」：rerank 只给 **0.014**；
- 「打电话时对方能听清我说话吗」→ 正确文档「通话降噪」：rerank 只给 **0.005**；
- 而该拒答的「支持哪些颜色」→ 无关文档却给 **0.039**。

也就是说：**bge-large-zh-v1.5（向量）和 bge-reranker-v2-m3（rerank）对「口语化中文改写」的语义匹配很弱**，正确文档和无关文档的分数混在 ~0.01 附近，任何阈值都无法干净分开。这不是代码问题，是模型上限。

**下一步方向（v3.5 / v4）**：把 rerank 换成 **LLM 判断**（用聊天大模型逐个判断「这段到底有没有回答到问题」），大模型对口语化语言的理解远强于 bge-reranker，能补上这块。
