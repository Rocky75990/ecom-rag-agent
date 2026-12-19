# 04 · SDD 研发流程 + Harness 底座 + AI Infra

> 本文回答三个工程化问题：AI 项目怎么"规格驱动"地研发（SDD）、Agent 多了怎么统一管控（Harness 底座）、项目多了怎么不重复造轮子（AI Infra）。三者的关系：**SDD 产出可回归的规格，Harness 执行并约束规格，AI Infra 提供统一的运行地基。**

---

## 1. SDD：为什么适合 AI 研发

传统软件"先写代码再补测试"在 AI 项目里失效，因为 AI 的行为由**多份可变资产**共同决定：prompt、模型版本、知识库、工具、few-shot、参数、护栏。任何一份变了，行为就漂移，且无法用单元测试兜底。

SDD 的核心主张：**规格（Spec）是唯一事实源，prompt/代码/评测都从规格派生，规格变了就自动触发回归。** 这与 `01` 的"知识契约先行"、`03` 的"评测门禁"完全一致，三者形成闭环。

### 1.1 一条 Agent 的 SDD 工件链

```
PRD(需求) → Agent Spec(YAML) → 评测规格(evalset+阈值)
          → 工具契约(JSON Schema) → prompt/代码 → 评测报告 → 发布单
```

**顺序不可颠倒**：Spec 不通过评审，不写 prompt；评测集不通过真值校验，不算完成；prompt/代码不通过门禁，不进入灰度。

### 1.2 五道门禁

| 门 | 名称 | 准入条件 | 谁拍板 |
|---|---|---|---|
| G0 | 立项 | PRD + 场景边界 + 知识契约 | AI PM + 业务 |
| G1 | 规格评审 | Agent Spec + 工具契约 + 评测规格 | 算法 + 后端 + 评测 |
| G2 | 离线评测 | 检索/生成/轨迹回归过阈值 | 评测工程师 |
| G3 | 安全红队 | 越权/注入/PII/合规 0 违规 | 安全合规 |
| G4 | 灰度 | 业务指标 + 事实错误率 + 稳定性达标 | 业务 + SRE |

### 1.3 Agent Spec 模板（示例，可直接作为脚手架）

```yaml
agent:
  id: product_consult
  version: 1.3.0
  kind: agent                 # agent | dag | pipeline
  description: 电商商品售前咨询

  model:
    primary: {provider: deepseek, model: xxx}
    fallback: {provider: deepseek, model: xxx-lite}
    routing:                  # 分级路由：简单意图走小模型
      - intent: [参数查询, 库存查询]
        model: {provider: deepseek, model: xxx-lite}

  knowledge_domains:           # 引用 knowledge-contract.yaml
    - product_spec
    - policy
  tools:
    - tool_id: get_price
      version: ^1.0.0
    - tool_id: get_stock
      version: ^1.0.0

  guardrails:
    no_number_without_tool: true     # 数字不出模型
    commitment_whitelist: [str]      # 承诺类话术白名单
    pii_mask: true
    acl_prefilter: true              # 权限前置
    escalation_intents: [投诉, 售后争议, 退款]   # 直接转人工

  slo:
    ttft_p95_ms: 2000
    e2e_p95_ms: 5000
    availability: 0.995

  budget:
    max_cost_per_session_cny: 0.15
    max_tokens_per_turn: 4000

  release:
    canary: {ratio: 0.1, channels: [xxx]}
    rollback_version: 1.2.9
```

**核心思想**：Agent 的行为边界（知识域、工具、护栏、预算、SLO、灰度）全部声明在 Spec 里，Harness 读取 Spec 执行并强制约束。**换模型、改 prompt 都不该动业务行为，只有改 Spec 才改行为。**

---

## 2. 目录结构与协作约定

```
agents/
  product_consult/
    agent.yaml            # Agent Spec（唯一事实源）
    prompt/               # 从 Spec 派生的提示词（含版本）
    tools/                # 工具实现 + 契约
    evals/                # 评测集引用 + 阈值
    changelog.md          # 行为变更记录
infra/
  gateway/  harness/  eval/  dam/  knowledge/
docs/
  prd/  adr/  specs/  runbooks/
```

约定：**改 prompt 必须同时改 Spec 或 changelog**；**任何进入 main 的变更必须携带一次评测运行记录（eval_run_id）**。

---

## 3. Harness 底座：控制面 / 数据面 / 观测面

> 原方案的"统一调度引擎"是对的，但只覆盖了"跑起来"。完整的 Harness 是三层。

### 3.1 三层结构

```
控制面 Control Plane（管什么能跑、怎么跑）
  Agent Registry(Manifest) │ 工具网关(Tool Gateway) │ 策略中心(预算/护栏/灰度/SLO)
  ─────────────────────────────────────────────────
数据面 Data Plane（实际执行）
  运行时 Runtime(状态机/DAG/Agent Loop) │ 记忆 Memory │ 检索/工具/素材适配器
  ─────────────────────────────────────────────────
观测面 Observability Plane（跑得对不对）
  统一 Trace │ 成本计量 │ 评测接入 │ 告警 │ 审计
```

### 3.2 组件清单

| 组件 | 职责 | 关键设计 |
|---|---|---|
| Agent Registry | 注册 Agent 及其版本、状态 | Spec 即注册内容，版本化、可回滚 |
| Tool Gateway | 工具注册/鉴权/限流/版本/契约校验 | 工具契约用 JSON Schema，版本化，MCP 风格 |
| Runtime | 状态机编排（LangGraph）+ 长流程（Temporal） | Agent 用 Loop，管线用 DAG，统一状态机 |
| Memory | 会话记忆、长期画像 | 按 tenant 隔离，可过期，含敏感信息策略 |
| 策略中心 | 预算熔断、护栏、灰度、HITL 规则 | 从 Spec 读取，运行时强制执行 |
| Trace/计量 | 全链路可观测 + 成本归集 | OTel GenAI + Langfuse，五维计量 |
| 评测接入 | 触发回归、门禁判定 | 与 CI/发布系统对接 |
| 意图路由 | 顶层意图识别 + intent→workflow 路由表 | 规则/小模型/大模型三级，低置信度澄清/转人工 |
| 工作流编排 | DAG 定义、条件/并行/HITL/重试/降级 | workflow 版本化可回滚，与 Runtime 协同 |

### 3.3 Harness 的三个"统一"

1. **统一契约**：所有 Agent 以 Manifest 声明知识域/工具/预算/SLO/护栏，Harness 校验并执行。
2. **统一 trace**：每个调用产出结构化 trace（trace_id → 步骤 → 工具 → 检索 → 生成 → 引用），可回溯、可审计、可复现。
3. **统一治理**：预算、权限、灰度、回滚、HITL 由 Harness 统一施加，Agent 无法绕过。

### 3.4 工具契约示例（JSON Schema）

```json
{
  "tool_id": "get_price",
  "version": "1.0.0",
  "input": {
    "type": "object",
    "properties": {
      "sku_id": {"type": "string"},
      "region": {"type": "string"}
    },
    "required": ["sku_id"]
  },
  "output": {
    "type": "object",
    "properties": {
      "price": {"type": "number"},
      "currency": {"type": "string"},
      "effective_from": {"type": "string"},
      "source": {"type": "string"}
    }
  },
  "acl": {"roles": ["customer", "agent"]},
  "rate_limit": {"rps": 100}
}
```

### 3.5 工作流定义示例（DSL）

```yaml
workflow:
  id: consult.spec
  version: 1.0.0
  trigger:
    intent: 商品参数咨询
    min_confidence: 0.75          # 低于阈值 → 澄清一次 → 转人工
  nodes:
    - id: retrieve
      type: rag                   # rag | tool | llm | guardrail | hitl | sub_workflow
      domain: product_spec
      acl_prefilter: true
    - id: verify
      type: guardrail
      rule: no_number_without_tool
    - id: answer
      type: llm
      mode: grounded              # 必须基于证据生成
  edges:
    - from: retrieve
      to: verify
    - from: verify
      to: answer
  on_low_confidence: [clarify_once, handoff.human]
  budget: { max_cost_cny: 0.15, max_tokens: 4000 }
  slo: { ttft_p95_ms: 2000, e2e_p95_ms: 5000 }
```

**要点**：workflow 是版本化的 DAG，节点可以是检索/工具/LLM/护栏/HITL/子工作流；**意图识别只负责"选哪条 workflow"，workflow 内部再决定"怎么做"**。两者分离，各自独立评测（意图路由准确率、轨迹合理性均见 `03` §3⑦）。

---

## 4. AI Infra：网关 / 日志 / 配额 / token

### 4.1 LLM 网关能力矩阵

| 能力 | 说明 | 优先级 |
|---|---|---|
| 鉴权 | 租户/应用级 API Key，与 SSO 打通 | P0 |
| 路由 | 按意图/模型分级路由（大模型→小模型），供应商故障切换 | P0 基础/P2 分级 |
| 计量 | token、调用次数、成本，五维归集 | P0 |
| 限流/配额 | 按 tenant/user/agent/model/scene 五维限流 | P0 |
| 日志/审计 | 请求/响应留痕（脱敏后），可审计 | P0 |
| 缓存 | 语义缓存，相似问题复用 | P2 |
| 预算熔断 | 超预算自动降级/告警/停用 | P1 |

### 4.2 配额与 token 管理模型

- **配额维度**：`tenant（租户/业务线） > user（用户/角色） > agent > model > scene（场景）`，逐层可覆盖。
- **配额类型**：token 数、请求数、成本（¥）、并发。
- **动作**：告警（80%）→ 限流（100%）→ 降级（小模型）→ 熔断（停止/转人工）。
- **成本归集**：token 成本 + 检索/存储 + 素材分发 + 人力摊薄，落到"单位会话成本"（见 `02` §9）。

### 4.3 日志与审计

- 结构化日志：`trace_id / session_id / tenant_id / user_id / agent_id / model / prompt_version / tool_calls / tokens / cost / latency / result`。
- **敏感字段脱敏后落盘**，原始内容按合规周期留存。
- 审计重点：越权尝试、注入尝试、成本异常、事实错误告警。

---

## 5. 与 DSH 的对照（可选参考）

你当前运行的 DeepSeek Harness 本身就是一套 Agent 底座，其设计有可借鉴之处：**Agent 预设（preset）、工具注册、技能加载（skill）、会话管理**，本质上就是"声明式 Spec + 统一运行时"。你的内部 Harness 可以把它当作一个**产品形态参考**：Agent 的 Manifest 对应 preset，工具契约对应 tool 定义，知识域对应 skill 加载。**不需要复制它的实现，但可以复用它的产品抽象**。

---

## 6. 最小可用集（避免基建无限膨胀）

P0 不要建"完整的 Harness + Infra"，先交付能闭环的最小集：

1. 一个 `agent.yaml` 格式 + 手工评审（不建注册中心，先建格式）；
2. 最小 LLM 网关（鉴权/路由/计量/日志/限流）；
3. 一套评测脚本 + 一个门禁脚本（跑不过就不合入）；
4. 一个 trace 记录约定（先落库，不上全量观测平台）。

P2/P3 再把"手工格式"升级为"注册中心 + 运行时"，把"脚本"升级为"评测平台"。**基建也遵循"先闭环后平台"，与业务模块同理。**

---

## 7. 三个文件的落地顺序总结

| 顺序 | 动作 | 对应 |
|---|---|---|
| 1 | 先写知识契约，再建数据 | `01` §4.1 |
| 2 | 按双平面+工具层建架构 | `02` §3 |
| 3 | 评测中台随行，门禁卡发布 | `03` |
| 4 | SDD 产出 Spec，Harness 执行，Infra 供地基 | 本文 |

---

*回到总览见 `README.md`；架构一页纸见 `architecture.html`。*
