# v3.5 · LLM 判官 rerank（突破口语化天花板）

> 在 v3 基础上，把 rerank 从 bge-reranker（交叉编码）换成 **LLM 判官（DeepSeek）**。
> 一句话：bge 对口语化改写打零分，LLM 懂口语化，所以把口语化改写题的召回全救回来了。

## 相比 v3 改了什么

| 维度 | v3 | v3.5 |
|---|---|---|
| rerank | bge-reranker-v2-m3（交叉编码） | **DeepSeek LLM 判官**（一次调用给所有候选逐段打 0~1 分） |
| 口语化改写 | 正确文档被打 0.001~0.057，被阈值过滤 | 正确文档打 0.7~1.0，正常召回 |
| 回答准确率 | 87.9% | **100%** |

## 关键：为什么 LLM 判官能突破

- bge-reranker 对「打电话时对方能听清我说话吗」→「通话降噪」只打 **0.005**（它不理解口语化改写）；
- DeepSeek 判官对同一对打 **0.7**（LLM 对口语化/改写类语义的理解远强于 bge 系列）。

## 目录结构（新增部分）

```
v3.5/
  rerank.py   # 三种 provider：none / api(bge) / llm(DeepSeek 判官)，llm 是默认
  .env        # LLM_EMBEDDING_API_KEY(SiliconFlow) + LLM_RERANK_API_KEY(DeepSeek)
  ...（其余继承 v3）
```

## 怎么跑

```bash
uv run python eval/run.py          # 58 条，回答 58/58 = 100%
python eval/run.py                 # 系统 Python + env.py 加载 .env 也行
```

## 评测结果

```
回答：58/58 = 100%（规格 38、政策 6、价格 5、投诉 3、未识别 6 全过）
意图：50/58 = 86.2%（关键词路由对改写题判「未识别」，但 RAG 仍正确回答）
检索：recall@5 = 0.966
```

## 剩下的一个诚实缺口：意图路由

回答 100% 了，但**意图路由还是 86.2%**——「打电话听清」「充满电能听多久」这类改写题，关键词路由识别不了，判成 `unknown`，再靠 RAG 兜底正确回答。所以：

- 功能上没问题（`unknown → RAG → LLM rerank` 能正确回答）；
- 但「意图分类」本身还没语义化，这是 **v3.6 / v4** 的方向（用 embedding/LLM 做语义路由，把改写题也正确归类）。

## 下一步
- **v3.6**：语义路由（意图也用 LLM/embedding 分类，补上意图 86.2% 的缺口）；
- 或 **v4**：记忆/状态工程化 + 可观测成本。
