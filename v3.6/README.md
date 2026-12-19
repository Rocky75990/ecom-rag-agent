# v3.6 · 语义路由 + 评测集/KB 扩容 + 本地 embedding

> 在 v3.5 基础上做了三件事：
> ① **语义路由**（关键词命中走规则，没命中用 DeepSeek 兜底）；
> ② **扩 KB + 扩评测集**（加第二个商品「绿联 P5 充电宝」，58 → 80 条，含多轮用例）；
> ③ **embedding 本地化**（sentence-transformers + bge-m3，零 API 费用）+ **同义词数据治理**。

## 当前状态

| 维度 | 值 |
|---|---|
| KB | 2 商品（HiTune T3 耳机 + 绿联 P5 充电宝），~47 chunk + 同义词别名 |
| 评测集 | 80 条（耳机 58 + 充电宝 16 + 多轮 6） |
| embedding | **本地 bge-m3**（sentence-transformers，无需 API） |
| 召回 | BM25 ∪ 向量并集（避免精确词被向量稀释） |
| rerank | DeepSeek LLM 判官 |

## 评测结果

```
向量检索：local:BAAI/bge-m3 | rerank：llm-rerank:deepseek-chat
检索：recall@5 = 0.947 | MRR = 0.845
意图：80/80 = 100%
回答：80/80 = 100%（规格 64、政策 8、价格 5、投诉 3 全过）
```

## 怎么跑（重要：现在走本地 embedding）

```bash
# 依赖：uv sync（会装 sentence-transformers + torch CPU）
# 运行：用 venv 里的 Python，.env 已配好 HF_HOME 指向模型缓存
uv run python eval/run.py
# 或
.venv\Scripts\python.exe eval/run.py
```

首次下载模型（仅一次）：
```powershell
$env:HF_ENDPOINT = 'https://hf-mirror.com'   # 国内镜像
$env:HF_HOME = '...\.hf-cache'
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"
```

## 三个关键技术决策（都值得记住）

1. **召回并集**：精确词（尺寸/型号）BM25 强、口语改写（多大个儿/多少瓦）向量强，单靠加权融合顾此失彼，所以用「BM25 ∪ 向量并集 → LLM rerank 精排」。

2. **同义词数据治理 > 换模型**：「沉不沉→净重」连最强的 Qwen3-Embedding-8B 都救不回（且要付费），但给 KB 加一个同义字段（`data/synonyms.json`）就免费解决了。

3. **数据补全**：「通话降噪是什么技术」失败是因为数据太简略（只写「AI 通话降噪」），补成完整表述后 LLM 判官才给高分——**判官打低分，先看数据是不是没说清**。

## 依赖

- `sentence-transformers`（本地 embedding，torch CPU 版）
- 本地模型缓存：`bge-m3`（~2.2GB，已下载到 `.hf-cache`）
- API：仅 DeepSeek（rerank + 语义路由）

## 下一步

模块一已完整闭环且本地化。剩余方向：
- **v4**：记忆/状态工程化（checkpoint + 跨会话），评测集已备好多轮用例；
- 或把 torch 换成 **CUDA 版**（你有 RTX 4060，本地 embedding 会快很多）。
