# TokenSense-PaperAgent

TokenSense-PaperAgent 是一个面向复杂学术问题的论文检索与排序系统。系统能够对用户 Query 进行复杂度路由和结构化解析，通过 OpenAlex、Semantic Scholar 等数据源召回候选论文，并使用规则排序器或 Qwen3 Reranker 完成候选粗排。同时，项目使用 SQLite 记录各阶段耗时、模型 Token 用量和调用状态。

## 运行环境

- Python 3.10 及以上版本
- 当前实现仅使用 Python 标准库，无需安装额外依赖
- 使用 Qwen Reranker 时需要 DashScope API Key
- 使用 DeepSeek 进行 Query 解析与扩展时需要 DeepSeek API Key

## 项目结构

```text
TokenSense-PaperAgent/
├── core/            # 配置、数据模型、复杂度路由、去重、主流程和结果渲染
├── llm/             # 基于大模型的 Query 解析与扩展
├── providers/       # OpenAlex、Semantic Scholar 数据源适配器
├── rerankers/       # 规则排序器和 Qwen3 Reranker
├── observability/   # SQLite 埋点、LLM 网关和用量报告
├── cli/             # 命令行实现
├── search.py        # 单次检索入口
├── eval.py          # 批量评测入口
├── gateway.py       # 可选的 OpenAI 兼容 LLM 网关
├── usage_report.py  # Token 与延迟统计入口
├── eval_queries.jsonl
└── .env.example     # 可公开的配置模板
```

## 环境变量配置

项目启动时会自动读取根目录下的 `.env`，不需要每次逐项执行 `export`。

使用 Qwen Reranker 的推荐配置：

```ini
# 文献数据源
BASELINE_PROVIDERS=openalex,semantic_scholar
OPENALEX_API_KEY=
OPENALEX_EMAIL=
SEMANTIC_SCHOLAR_API_KEY=
SEMANTIC_SCHOLAR_DELAY_SECONDS=1.0
SEMANTIC_SCHOLAR_MAX_RETRIES=2

# Query 解析与扩展；Key 为空时使用关键词回退方案
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 候选论文排序：rules 或 qwen
BASELINE_RERANKER=qwen
DASHSCOPE_API_KEY=
QWEN_RERANK_BASE_URL=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
QWEN_RERANK_MODEL=qwen3-rerank
QWEN_RERANK_INPUT_LIMIT=100
QWEN_RERANK_TOP_N=30
QWEN_RERANK_DOCUMENT_MAX_CHARS=2400

# 候选数量与最终输出数量
BASELINE_MAX_CANDIDATES=120
BASELINE_TOP_K=30

# SQLite 用量统计
BASELINE_TELEMETRY_ENABLED=1
BASELINE_TELEMETRY_DB=telemetry.sqlite3

# 默认不启用本地 LLM 网关
BASELINE_LLM_GATEWAY_ENABLED=0
```

OpenAlex 和 Semantic Scholar 的 Key 可以留空，但匿名请求可能受到更严格的频率限制。如果未配置 `DEEPSEEK_API_KEY`，系统会使用本地关键词规则生成 QueryPlan；如果选择 Qwen 排序但未配置 `DASHSCOPE_API_KEY`，系统会自动回退到规则排序。

## 运行一次检索

```bash
python3 search.py \
  --query "Find papers after 2023 on graph-enhanced long-term memory for LLM agents, focusing on memory updating and retrieval, excluding surveys"
```

指定输出目录：

```bash
python3 search.py \
  --query "寻找2023年以后基于图结构的大模型智能体长期记忆研究" \
  --output-dir outputs/graph_memory
```

未指定输出目录时，结果会写入：

```text
outputs/<时间戳>/results.json
outputs/<时间戳>/results.md
```

`results.json` 包含 QueryPlan、路由结果、API 调用信息、排序器信息、各阶段用量和结构化论文结果；`results.md` 提供便于阅读的论文列表。

## 查询复杂度路由

检索前，系统会将 Query 分为四类：

| 类型 | 说明 | 处理方式 |
|---|---|---|
| `direct` | 简短、明确、单一主题 | 使用原始 Query、小召回预算，并跳过 LLM Query 解析 |
| `constrained` | 包含年份、会议、作者、排除条件或多个约束 | 生成结构化 QueryPlan，并使用多个检索式和数据源 |
| `exploratory` | 综述、比较、趋势、研究空白等开放问题 | 使用最大的 Query 扩展和候选召回预算 |
| `clarify` | 简短但存在明显歧义 | 当前命令行版本不阻塞询问，按照受约束路径保守检索 |

路由结果会写入 `results.json` 的 `metadata.routing`。

## 多源召回与候选排序

复杂 Query 的默认流程为：

```text
Query复杂度路由
→ Query解析与扩展
→ OpenAlex和Semantic Scholar多源召回
→ 候选论文去重
→ 最多保留120篇候选
→ 规则排序或Qwen3 Reranker
→ 输出Top-30
```

### 规则排序

在 `.env` 中设置：

```ini
BASELINE_RERANKER=rules
```

规则排序综合考虑主题匹配、约束匹配、方法匹配、引用量、时效性、数据源一致性和摘要完整性。该模式不调用 DashScope，不产生 Qwen Token。

### Qwen3 Reranker

在 `.env` 中设置：

```ini
BASELINE_RERANKER=qwen
DASHSCOPE_API_KEY=<your-dashscope-api-key>
QWEN_RERANK_INPUT_LIMIT=100
QWEN_RERANK_TOP_N=30
```

系统将用户原始需求和结构化约束作为 Query，将每篇论文的标题、摘要、年份、会议和引用量组合为 Document，最多向 Qwen 提交100篇候选并返回Top-30。接口失败、Key缺失或响应格式异常时会自动回退到规则排序。

## SQLite Token 与阶段用量统计

每次运行都会生成：

- `run_id`：一次完整检索任务的标识；
- `tool_call_id`：一次工具调用的标识；
- `stage`：当前处理阶段。

当前阶段包括：

```text
query_route
query_parse_expand
provider_search
candidate_dedup
rule_rerank / qwen_rerank
output_render
```

SQLite 默认保存到：

```text
telemetry.sqlite3
```

查看全部运行的模型用量：

```bash
python3 usage_report.py
```

查看指定运行：

```bash
python3 usage_report.py --run-id run_xxx
```

直接查询数据库：

```bash
sqlite3 telemetry.sqlite3 \
  "SELECT provider, model, stage, input_tokens, output_tokens, total_tokens, latency_ms, status
   FROM llm_calls
   ORDER BY id DESC;"
```

DeepSeek Chat API 通常会返回输入、输出和总 Token。DashScope Reranker 当前可能只返回 `total_tokens`，因此报告中的 Qwen `input` 和 `output` 可能显示为0，但 `total`、调用状态和延迟仍会正常记录。

## 可选的 LLM 网关

当前项目可以直接读取 DeepSeek 和 Qwen API 响应中的 `usage` 并写入 SQLite，因此单机原型阶段不要求启动网关。

网关主要用于后续 MCP、多模型、多用户场景，提供统一鉴权、调用归因、重试、限流和预算治理。当前网关只代理 OpenAI 兼容的 `/chat/completions`，Qwen Reranker 仍由其适配器直接统计。

如需启用 DeepSeek 网关，在 `.env` 中设置：

```ini
DEEPSEEK_BASE_URL=http://127.0.0.1:8765/v1
BASELINE_LLM_GATEWAY_ENABLED=1
```

然后启动：

```bash
python3 gateway.py \
  --host 127.0.0.1 \
  --port 8765 \
  --upstream-base-url https://api.deepseek.com \
  --provider deepseek \
  --db telemetry.sqlite3
```

不使用网关时恢复：

```ini
DEEPSEEK_BASE_URL=https://api.deepseek.com
BASELINE_LLM_GATEWAY_ENABLED=0
```

这两个配置必须配套，避免 DeepSeek 用量重复记录或漏记。

## 批量评测

```bash
python3 eval.py \
  --queries eval_queries.jsonl \
  --output-dir outputs/eval
```

每个 Query 会生成独立结果目录，汇总信息写入：

```text
outputs/eval/summary.json
```

## 当前范围

当前版本已经实现 Query 复杂度路由、Query 解析与扩展、多源召回、候选去重、规则/Qwen可选重排、JSON/Markdown输出和SQLite阶段统计。

引用链递归检索、Top-30之后的LLM精排、全文PDF证据抽取和MCP封装尚未接入，将作为后续增强模块。
