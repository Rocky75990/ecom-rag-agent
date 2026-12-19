# v1 · 可评测的单 Agent 咨询闭环

> 零第三方依赖（纯 Python 标准库 + sqlite3），拿到就能跑。
> 这是「从会调 SDK 到能做工程」的第一个版本：核心不是回答得有多聪明，而是**回答能引用来源、能跑评测出分**。

## 目录结构

```
v1/
  config.json      # 模型配置（不填 api_key 就用 Mock，离线可跑；已 gitignore）
  config.example.json  # 配置模板，新环境复制为 config.json 再填 Key
  db.py            # SQLite 知识库 + 简易检索（中文二元组 + IDF 加权）
  llm.py           # LLM 客户端：OpenAI 兼容 + Mock 兜底
  agent.py         # ReAct 主循环（search_knowledge / finish）
  cli.py           # 交互式命令行
  data/
    manual.txt     # 商品手册（绿联 HiTune T3 真实参数）
    faq.json       # FAQ
    policy.json    # 售后政策
  eval/
    cases.json     # 40 条评测集（20 事实 + 10 多轮 + 5 超出范围 + 5 工具调用）
    judge.py       # 规则判官（关键词 / 禁止词 / 引用）
    run.py         # 跑分入口
```

## 怎么跑

```bash
# 1) 交互提问（Mock 模式，无需联网/Key）
python cli.py
python cli.py --mock          # 强制 Mock，即使配了 Key

# 2) 跑评测（自动建库 + 灌数据 + 逐条打分）
python eval/run.py
python eval/run.py --mock     # 强制 Mock（冒烟回归用，快且可复现）
python eval/run.py --limit 5  # 只跑前 5 条，调试用
python eval/run.py --out eval/results/base.json   # 指定结果路径
```

每次评测都会在 `eval/results/` 下留一份 JSON（总体/分维度/分题型/失败原因），便于对比两次改动的分数差。


预期：Mock 模式下 40 条用例总体通过率 ≈ 100%（这是基线，证明「检索→回答→引用→评测」全链路跑通）。

## 数据来源（真实产品）

知识库用的是**绿联 HiTune T3 真无线降噪蓝牙耳机**（型号 WS106）的官方真实数据：

- 商品参数 / 包装清单 / FAQ：[绿联官网产品页](https://www.lulian.cn/product/920.html)
- 售后政策（7 天退换 / 15 天换货 / 保修 12 个月）：[售后服务政策](https://www.lulian.cn/service/673.html)、[保修期限明细表](https://www.lulian.cn/service/675.html)

**一处数据清洗**：官方参数表把蓝牙协议写成「HFP、AMP、AVRCP」，其中「AMP」是「A2DP」的笔误，本仓库已校正为 A2DP。这就是数据中台「清洗」的落地：参数以官方参数表为准，明显的源数据错误在校对时修正并留痕。

## 切到真实模型

复制配置模板再填 Key（`config.json` 已在 `.gitignore` 里，不会被提交）：

```bash
cp config.example.json config.json
```

```json
{
  "llm": {
    "chat_completions_url": "https://api.deepseek.com/chat/completions",
    "api_key": "你的KEY",
    "model": "deepseek-chat"
  }
}
```

或用环境变量（不落盘 Key）：`LLM_API_KEY` / `LLM_URL` / `LLM_MODEL`。

> 真实模型是非确定性的，通过率可能不是 100%——这恰恰是评测的价值：你能看到哪条 prompt 改动让分数涨了、哪条让分数跌了。

## 这版为什么这样设计

1. **先写评测集再写 agent**：`eval/cases.json` 是「怎么算对」的合同，agent 只是去满足它。
2. **Mock 兜底**：没有 Key 也能跑通全链路，学习归因不被网络/计费干扰。
3. **引用即证据**：每个答案带 `[来源: xxx]`，对应评测设计的「证据支撑」维度。
4. **检索可换**：`db.py` 的 `search()` 是唯一检索入口，v2 只需替换它（换 FTS5+向量+rerank），agent 和评测都不用改。
5. **超出范围要拒答**：`out_of_scope` 题是「用户真可能问耳机、但知识库没有」的问题（如无线充电、颜色、延迟、App、aptX），agent 用 `min_score` 置信度阈值判断「证据不足就拒答」，对应评测设计的「拒答合理性 / 无证据幻觉率」。
6. **价格走工具**：`tool_call` 题考察「价格这类动态事实必须调用工具而非检索」，对应「数字不出模型」；v1 价格是 mock 常量（199 元），v3 接真实 API。

## v2 会改什么

- 检索：二元组打分 → FTS5(BM25) + 向量双路 + rerank，并给评测集加 query→doc 标注算 recall@k
- 意图路由：intent → workflow 路由表
- 编排：ReAct 循环 → LangGraph 显式状态机
