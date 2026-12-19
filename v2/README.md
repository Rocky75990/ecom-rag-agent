# v2 · RAG 工程化 + 意图路由 + 工作流

> 在 v1 基础上优化：检索换成 BM25、加意图路由、加 recall@k 评测。仍零第三方依赖（纯标准库 + sqlite3）。

## 相比 v1 改了什么

| 维度 | v1 | v2 |
|---|---|---|
| 检索 | 二元组 + n/df 加权 | **BM25**（TF 饱和 + 文档长度归一化 + log-IDF）+ rerank（标题/整串命中） |
| 架构 | ReAct 工具循环 | **意图路由 + 工作流分派**（RAG / 价格工具 / 转人工 / 拒答） |
| 评测 | 只评回答 | **检索 / 意图 / 回答 三者分开评**（评测对象分离） |
| 片段标识 | 自增 id | 稳定 `doc_id`（如 `manual:蓝牙版本`），可标注 query→doc |

## 目录结构

```
v2/
  config.json         # 模型 + 检索参数(top_k/k1/b) + 价格
  db.py               # BM25 检索器（含稳定 doc_id + rerank）
  llm.py              # 根据证据生成回答（比 v1 简单，无需工具调用循环）
  router.py           # 意图路由：关键词 -> 意图 -> 工作流
  agent.py            # 路由 + 工作流分派
  cli.py              # 交互式命令行
  data/               # 绿联 HiTune T3 真实数据（复用 v1）
  eval/
    cases.json        # 43 条（含 intent + gold_docs 标注）
    judge.py          # 回答判官（关键词/禁止词/引用）
    retriever_eval.py # recall@k / precision@k / MRR
    run.py            # 三合一评测入口
```

## 怎么跑

```bash
python cli.py          # 交互提问
python eval/run.py     # 检索 + 意图 + 回答 三合一评测
```

## 评测的三层

1. **检索**（retriever_eval）：对带 `gold_docs` 的用例算 recall@5 / precision@5 / MRR。
2. **意图**（router）：关键词路由的准确率。
3. **回答**（judge）：关键词 / 禁止词 / 引用。

## 这一版刻意没做（留到 v2.5 / v3）

- **向量检索（dense embedding）**：需要本地 embedding 模型或 embedding API，依赖重；而且语义检索才能解决「真无线耳机 vs 无线充电」这类词义碰撞。
- **LangGraph 工作流**：v2 用轻量「路由 + 分派」实现工作流，够用且零依赖；LangGraph 留给需要复杂状态机/HITL 的版本。
- **交叉编码 rerank**：v2 的 rerank 是「标题/整串命中」的轻量版，真正的 cross-encoder 留给后续。

## 数据来源

知识库用的是**绿联 HiTune T3 真无线降噪蓝牙耳机**（型号 WS106）官方真实数据：绿联官网产品页与售后政策页（见 v1 README）。蓝牙协议字段官方笔误「AMP」已校正为「A2DP」。
