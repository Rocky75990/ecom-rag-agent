# v5 · 工程化 + 多 Agent（FastAPI + Redis + FAISS + LangGraph 双 Agent）

> 在 v4 基础上补「工程化三层 + 多 Agent」。中间件对应真实需求；多 Agent（LangGraph 调度 consult + recommend）对应「导购」这个真实场景。

## 三个中间件 ↔ 真实需求

| 中间件 | 真实需求 | 实现 |
|---|---|---|
| **FastAPI** | 把 CLI 包成对外服务 | `app.py`：`POST /chat` + `GET /health` |
| **Redis** | 高频问答缓存 + 会话缓存（热路径） | `cache.py`：答案缓存(string+ttl) + 会话消息(list) |
| **FAISS** | 向量检索规模化（47 条 → 可扩到百万条） | `hybrid.py`：`IndexFlatIP` 替代暴力余弦 |

## 架构

```
HTTP 客户端
  → FastAPI (app.py /chat)
    → ConsultAgent.answer()
      → 答案缓存命中？(Redis) ──是──> 直接返回
      → 会话历史 (Redis list)
      → 路由 → 混合检索 (BM25 ∪ FAISS向量) → LLM rerank → 生成
      → 会话写回 Redis + 画像写 SQLite + trace 写 SQLite
```

## 评测结果

```
向量检索：local:BAAI/bge-m3 | rerank：llm-rerank:deepseek-chat | cache: redis
检索：recall@5 = 0.893 | MRR = 0.772
意图：112/112 = 100%（含推荐 4/4）
回答：112/112 = 100%
```

## 服务化演示

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question":"耳机续航多久"}'
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question":"这款耳机多少钱","session_id":"s2","user_id":"u1"}'
```

实测：会话1 说预算 → 会话2 自动召回「（在您的预算 200 元以内）」。

## 一个真实的工程坑（面试好素材）

服务化后第一次跑，`/chat` 带 session_id 的请求报 500：

```
sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that same thread.
```

**根因**：SessionStore 在主线程创建，FastAPI 在线程池里调用它 → SQLite 连接跨线程。
**修复**：`sqlite3.connect(..., check_same_thread=False)`（并注明：生产并发写要加锁/连接池）。

这就是「服务化」和「脚本」的区别——线程模型、连接生命周期这些问题，只在真正起服务时才会暴露。

## Redis 的降级策略

真实 Redis 连不上时（Windows 本机没装），自动切 `fakeredis`（内存版，API 与真实 Redis 一致）。
换真实 Redis 只改 `config.json` 的 `cache.url`。

```json
"cache": { "provider": "redis", "url": "redis://localhost:6379/0" }
```

## 部署（Docker + MySQL 可插拔）

- `Dockerfile`：容器化 FastAPI 服务（构建时把 bge-m3 打进镜像，约 3GB）。
- `docker-compose.yml`：一键起 MySQL + 应用，应用通过 `STORE_PROVIDER=mysql` 切到 MySQL。
- **持久化层可插拔**：`memory.py` 的 `build_store()` 按 `store.provider` 选 SQLite（默认）或 MySQL（pymysql），环境变量可覆盖。

```bash
# 本机无 Docker：SQLite 直接跑（默认）
uv run python eval/run.py

# 有 Docker：MySQL + 应用一键起
docker compose up --build
```

## 依赖

- 新增：`fastapi` `uvicorn` `redis` `fakeredis` `faiss-cpu` `pymysql` `langgraph`
- 保留：`sentence-transformers`（本地 embedding）+ DeepSeek API（rerank/路由）

## 多 Agent（LangGraph 双 Agent）

`harness.py` 用 LangGraph StateGraph 调度两个 Agent：

| Agent | 职责 | 触发意图 |
|---|---|---|
| `consult`（ConsultAgent） | 参数/政策/价格/投诉咨询 | spec / policy / price / complaint |
| `recommend`（RecommendAgent） | 导购推荐（按品类 + 画像预算过滤） | recommend |

演示：`python demo_harness.py`（推荐类 → recommend Agent，咨询类 → consult Agent，trace 记录分派到哪个 Agent）。

## 进阶升级（对标工程化简历的 4 个机制）

| 机制 | 实现 | 效果 |
|---|---|---|
| **增量索引** | `db.py` 加 `content_hash` + `refresh()`：按 chunk hash 只增删改变化的 chunk | 文档改了不用全量重建，`{added,updated,deleted,changed}` |
| **分层缓存** | `cache.py` 加 `LayeredCache`：L1 进程内 LRU + L2 Redis（fakeredis 兜底） | 最热问题 0 网络开销，L2 命中回填 L1 |
| **工厂模式解耦** | `factory.py`：`ComponentFactory` 注册 embedding/rerank/cache/store | Agent 只依赖工厂，换实现只改配置 |
| **分层上下文压缩** | `compress.py` `compress_history_layered`：L1 最近轮原文 + L2 摘要 + L3 再摘要 | 长对话超预算时逐层压缩 |
| **Skill 路由 / 工具调用** | `skills.py` `SkillRegistry`：intent → skill → workflow 入口；`tool_list()` 给 LLM 做 Function Calling 定义 | 4 个 skill：rag / price / recommend / handoff |

冒烟验证：
- 增量索引：删 1 条 → `refresh()` 返回 `{'added': 1, 'changed': True}`；
- 分层缓存：`layered(redis)`，L1 命中；
- Skill：推荐→recommend、续航→rag。

## 服务加固（鉴权 / 限流 / SSE）

| 项 | 实现 | 验证 |
|---|---|---|
| **API Key 鉴权** | 环境变量 `API_KEY`，请求头 `X-API-Key` | 无 key → 401 |
| **限流** | 滑动窗口 `RATE_LIMIT_RPM`（默认 60/分钟） | 第 4 次 → 429 |
| **SSE 流式** | `POST /chat/stream`，`StreamingResponse` + `text/event-stream` | 返回 `status:thinking`→`delta`→`[DONE]` |

## 真实增量向量 + CI

- **增量向量**：`db.refresh()` 返回 `added_ids/updated_ids/deleted_ids`，`hybrid.reload(changed_ids)` 只重嵌变化的文档（删 1 条后只重嵌 1 个，而非 47 个）；
- **CI 评测门禁**：`.github/workflows/eval.yml`，push 自动跑评测，`总体通过率 100%` 才通过。

## 前端（Streamlit 可交互 Demo）

```bash
streamlit run streamlit_app.py      # 自动打开浏览器，http://localhost:8501
```

- 聊天界面（多轮对话，会话 ID 隔离）；
- 侧边栏展示 Skill 工具 + 商品目录；
- 每条回答下方标注「命中的意图 / skill / 商品 / 耗时」。

## 下一步

模块一（商品咨询）已完整闭环：检索 + 路由 + rerank + 记忆 + 观测 + 服务化 + 缓存 + 向量库 + **多 Agent 导购**，112/112。剩余方向：
- **模块二/三**：自媒体图文 DAG、直播切片 DAG（异步任务 → 消息队列，补 Kafka/RabbitMQ）；
- 或把 `recommend` 从「规则推荐」升级为「LLM 语义推荐」。
