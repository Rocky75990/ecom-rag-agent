# 电商商品咨询 RAG-Agent（自研，112 用例评测全绿）

> 从零手写 RAG + Agent 全链路：检索 → 路由 → rerank → 记忆 → 观测 → 多 Agent → 工程化。
> 每个版本都有可复现的评测分数，v1 40/40 → v5 112/112。

## 核心亮点

- **手写全链路**：自研 BM25、混合检索（BM25∪向量）、LLM 判官 rerank、语义路由、显式状态机、ReAct，不依赖 LangChain，深入理解各环节原理；
- **评测驱动**：三层门禁（检索 recall@5 / 意图 / 回答），112 用例，v1→v5 每版分数可追溯；
- **突破模型天花板**：定位 bge 对口语化改写失效（打 0.001~0.057），用 LLM 判官 rerank + 同义词数据治理把回答从 87.9% 拉到 100%；
- **记忆/状态**：会话 checkpoint、跨会话用户画像、上下文压缩、真指代消解、trace 成本观测；
- **多 Agent + 工程化**：LangGraph 双 Agent（咨询 + 导购）、FastAPI、Redis、FAISS、MySQL/SQLite 可插拔、Docker。

## 架构

```
HTTP 客户端
  → FastAPI (/chat)
    → Harness（LangGraph 多 Agent 调度）
        ├─ recommend 意图 → 导购 Agent（品类 + 画像预算过滤）
        └─ 其他意图      → 咨询 Agent
              → 答案缓存命中？(Redis) ──是──> 直接返回
              → 意图路由（关键词 → LLM 语义兜底）
              → 混合检索（BM25 ∪ FAISS 向量）
              → LLM 判官 rerank（相关性打分）
              → 生成（证据式回答，无据拒答）
              → 记忆写回（会话 Redis + 画像/观测 MySQL·SQLite）
```

## 评测结果（112 用例）

| 指标 | 值 |
|---|---|
| 检索 recall@5 | 0.893 |
| 检索 MRR | 0.772 |
| 意图路由 | 112/112 = 100% |
| 回答质量 | 112/112 = 100% |

用例覆盖：规格 / 政策 / 价格 / 投诉 / 推荐 / 超范围 / 口语化改写 / 多轮真指代。

## 快速开始

```bash
# 1) 安装依赖（建议 Python 3.12）
cd v5
pip install -r requirements.txt   # 或用 uv：uv sync

# 2) 配置 DeepSeek key（rerank + 语义路由用）
# 复制 .env 里的 LLM_RERANK_API_KEY 换成你自己的

# 3) 跑评测（112/112）
python eval/run.py

# 4) 起服务
python -m uvicorn app:app --port 8000
# GET  /health   健康检查
# POST /chat     {"question":"耳机续航多久","session_id":"s1","user_id":"u1"}
```

首次会下载 embedding 模型（bge-m3，约 2.2GB，国内可设 `HF_ENDPOINT=https://hf-mirror.com`）。

## 版本演进（每个版本解决一个真实问题）

| 版本 | 关键增量 | 结果 |
|---|---|---|
| v1 | ReAct + SQLite + 评测门禁（先立「怎么算对」） | ✅ 40/40 |
| v2 | BM25 + 意图路由 + 工作流 + recall@k 评测 | ✅ 43/43 |
| v2.5 | 混合检索（BM25 + 向量） | ✅ 43/43 |
| v3 | 显式状态机 + 交叉编码 rerank | ✅ 51/58（bge 天花板） |
| v3.5 | LLM 判官 rerank（突破口语化天花板） | ✅ 58/58 |
| v3.6 | 语义路由 + 多商品 + 本地 embedding + 同义词治理 | ✅ 80/80 |
| v4 | 记忆/状态工程化 + 可观测成本 | ✅ 82/82 |
| v5 | 工程化（FastAPI/Redis/FAISS/MySQL）+ LangGraph 多 Agent | ✅ 112/112 |

## 目录结构

```
v5/                      ← 最新版本（完整）
  agent.py               咨询 Agent（工作流 + 记忆 + 缓存 + 观测）
  harness.py             LangGraph 多 Agent 调度（consult + recommend）
  recommend.py           导购 Agent（品类 + 画像预算过滤）
  db.py / hybrid.py      自研 BM25 + 混合检索（BM25 ∪ FAISS）
  rerank.py              LLM 判官 rerank（DeepSeek）
  router.py              意图路由（关键词 → LLM 语义兜底）
  memory.py              SQLite/MySQL 可插拔（画像 + trace）
  cache.py               Redis 答案缓存 + 会话缓存（fakeredis 兜底）
  compress.py            上下文压缩 + 语义画像抽取
  app.py                 FastAPI 服务
  eval/                  三层评测（cases.json + judge + run）
  data/                  真实商品数据（绿联 HiTune T3 耳机 + P5 充电宝）
v1/ ~ v4/                历史版本（每版独立可跑）
```

## 技术栈

Python · FastAPI · LangGraph · FAISS · Redis · sentence-transformers · SQLite/MySQL · DeepSeek API
