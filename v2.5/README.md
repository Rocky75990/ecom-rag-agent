# v2.5 · 混合检索（BM25 + 向量）

> 在 v2 基础上加「向量检索」层，补齐 BM25 的词汇缺口（「满电能听多久」→「续航时间」）。
> 默认 `embedding.provider = none`（纯 BM25，零依赖、离线可跑）；配了 api/local 自动切混合检索，缺 Key 时**自动降级**而不是崩溃。

## 相比 v2 改了什么

| 维度 | v2 | v2.5 |
|---|---|---|
| 检索 | 纯 BM25（字面匹配） | 混合检索：BM25 + 向量，`weighted`（min-max 归一后加权）或 `rrf`（排名融合） |
| 拒答判据 | 融合分 ≥ min_score（尺度漂移，实际形同虚设） | **双信号绝对阈值**：`bm25 ≥ min_bm25` 或 `cos ≥ min_dense` |
| embedding | 无 | 可插拔 `none` / `local` / `api`，缺失时降级 + 警告 |
| 评测 | 三对象分离 | 三对象分离 + 分数分布分析 + 结果落盘 JSON |

## 目录结构（新增部分）

```
v2.5/
  embedding.py            # embedding 提供器：none / local / api（含降级）
  hybrid.py               # 混合检索：weighted / rrf，输出 bm25 / dense / norm 三个量
  env.py                  # 极简 .env 加载器
  eval/semantic_demo.py   # 语义对照（BM25 vs 混合）
  eval/score_profile.py   # 分数分布分析（定阈值前先跑这个）
  eval/retriever_eval.py  # 检索单项评测的 CLI 入口
  eval/results/           # 每次评测的结果 JSON
  ...（其余复用 v2）
```

## 怎么跑

```bash
uv run python eval/run.py              # 43 条全量评测
python eval/run.py --mock              # 强制 MockLLM（冒烟，免费可复现）
python eval/run.py --limit 5           # 只跑前 5 条
python eval/retriever_eval.py          # 只评检索（recall/precision/MRR）
python eval/semantic_demo.py           # 语义对照
python eval/score_profile.py           # 分数分布，用于重新定阈值
python cli.py --mock                   # 交互问答
```

密钥放 `.env`（已 gitignore）。缺 Key 时会打印一行警告并降级为纯 BM25，不会中断评测。

## 融合方式怎么选（实测数据）

30 条带 gold 标注的用例，切片 29 个，embedding 为 `BAAI/bge-large-zh-v1.5`：

| 配置 | recall@5 | MRR |
|---|---|---|
| 纯 BM25 | 1.000 | 0.967 |
| weighted α=0.7（旧默认） | 1.000 | 0.933 |
| **weighted α=0.3（当前）** | **1.000** | **0.983** |
| rrf α=0.3 | 1.000 | 0.967 |
| rrf α=0.7 | 1.000 | 0.890 |

结论：语义权重越高，精确术语题越容易被排乱；α=0.3 + weighted 是本数据集的最优点。
`rrf` 对分数尺度免疫，但在这个「术语密集 + 库很小」的场景里不如归一化加权。

## 阈值怎么定的（不是拍脑袋）

`eval/score_profile.py` 实测（top1）：

| 指标 | gold 用例最低 | 无证据问题 |
|---|---|---|
| BM25 | 3.308 | 3.16–3.35（「煮咖啡」「太阳能充电」） |
| 余弦 | 0.301 | 0.36–0.47 |

两者的分布**有重叠**，所以阈值只能挡住「字面零命中且语义也低」的乱问（实测挡下「IPX8 防水」「NFC 配对」「颜色」「aptX」四类），挡不住「字面很像但答案不在」的问题。当前取 `min_bm25=2.5`、`min_dense=0.45`：保住全部 30 条 gold，同时拒掉上述四类。

## 已知限制（重要）

1. **语义碰撞没被阈值修好。**「支持无线充电吗」BM25 6.12、余弦 0.55，两个信号都过线，仍会拿「耳机充电时长」作答。向量只是把它从「品名（真无线耳机）」换成了「充电时长」，误召回换了对象，没消失。正解是 rerank / 证据充分性判定（v3）。
2. **评测集问法太友好。** 30 条 gold 用例的问法几乎都用语料原词，所以 BM25 recall@5 就已经 1.0，向量的增益被天花板掩盖。要看到真实缺口，需补「满电能听多久」「戴着跑步会掉吗」这类改写问法。
3. **生成环节用 Mock 时会回显证据**，所以回答评测 43/43 只证明检索命中 + 引用格式，不证明生成质量。接真实模型后分数会掉。
4. **意图路由是关键词表**，43/43 是词表覆盖的结果，不是泛化能力；词表外的新说法会直接落到 reject。

## 启用向量（二选一）

**方式 A · API**（推荐，零安装）：

```json
"embedding": {
  "provider": "api",
  "model": "BAAI/bge-large-zh-v1.5",
  "url": "https://api.siliconflow.cn/v1/embeddings",
  "api_key": ""
}
```

Key 放 `.env` 的 `LLM_EMBEDDING_API_KEY`（或环境变量），不要写进 config.json。

**方式 B · 本地模型**（需 `pip install sentence-transformers`，会拉 PyTorch）：

```bash
pip install sentence-transformers
# config.json: embedding.provider -> "local"
```

装不上或下不到模型时，程序会打印警告并降级为纯 BM25。
