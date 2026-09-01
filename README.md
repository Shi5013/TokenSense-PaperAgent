# TokenSense-PaperAgent

TokenSense-PaperAgent 是一个面向复杂学术问题的多源论文检索与排序原型。系统保留原始 Query，执行确定性约束提取和结构化 Query 解析，按复杂度与领域选择数据源，对候选去重、过滤、粗排，再由 Qwen3 Reranker 筛选最多 Top-30，并综合相关性、发表时间、引用影响和 venue 等级计算确定性的最终排名。最终只生成一份统一 JSON，并由 Python 渲染器生成 HTML 可视化。当前实现不涉及模型微调。

## 主要能力

- `direct`、`clarify`、`constrained`、`exploratory` 四类查询路由；
- 年份、venue、引用数、开放获取和排除条件的规则提取与硬过滤；
- DeepSeek 单次结构化解析，失败或未配置 Key 时使用可解释规则回退；
- OpenAlex、Semantic Scholar 通用召回；
- 将 LLM 解析结果编译为 provider-specific 短 query，并把年份转换为 API 过滤参数；
- 候选不足时自动补跑尚未使用的 query，Semantic Scholar 使用独立 1 RPS 限流；
- 生物医学 Query 按需增加 PubMed，不关闭通用来源；
- 低召回、开放全文或 exploratory 场景可补充 CORE 和 SerpAPI Google Scholar；
- HTTP 缓存、调用预算、指数退避和单来源失败降级；
- DOI → PMID/arXiv ID → 标题/年份/第一作者的多级去重；
- 规则粗排后调用 Qwen3 Reranker，最多输出 Top-30；
- 使用 `0.80R + 0.08T + 0.08C + 0.04V` 计算可解释最终得分；
- 从 DeepSeek 和 DashScope 响应的 `usage` 字段直接统计 Token；
- 稳定 venue ID/ISSN 匹配、统一 JSON、真实多关系图谱和零依赖 HTML 可视化。

## 运行环境

- Python 3.10 及以上版本；
- 使用 Qwen3 Reranker 时需要 DashScope API Key；
- 使用 DeepSeek 结构化解析时需要 DeepSeek API Key。

## 项目结构

```text
TokenSense-PaperAgent/
├── core/              # 配置、模型、路由、约束、流水线、JSON与可视化
├── llm/               # Query 结构化解析
├── providers/         # 五个学术数据源适配器及缓存/重试
├── rerankers/         # 规则粗排和 Qwen3 Reranker
├── observability/     # 直接 Token 统计与阶段耗时
├── schemas/           # Top-30 JSON Schema
├── cli/               # 检索和批量评测命令
├── search.py          # 单次检索入口
├── eval.py            # 批量评测入口
├── visualize.py       # 已有 Top-30 JSON 的可视化入口
└── usage_report.py    # Token 汇总入口
```

## 配置

复制 `.env.example` 为 `.env` 后填写需要的 Key。项目会自动读取根目录 `.env`，进程环境变量优先。

最小配置：

```ini
BASELINE_PROVIDERS=openalex,semantic_scholar,pubmed
OPENALEX_API_KEY=
OPENALEX_EMAIL=
SEMANTIC_SCHOLAR_API_KEY=
SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS=1.0
PUBMED_API_KEY=
PUBMED_EMAIL=

DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash

BASELINE_RERANKER=qwen
DASHSCOPE_API_KEY=
QWEN_RERANK_MODEL=qwen3-rerank
QWEN_RERANK_INPUT_LIMIT=100
QWEN_RERANK_TOP_N=30
BASELINE_TOP_K=30

VENUE_RANKINGS_FILE=resources/venue_rankings.json
VENUE_MIN_COVERAGE=0.70

GRAPH_EXPAND_ENABLED=1
GRAPH_SEED_COUNT=10
GRAPH_MAX_NEIGHBOR_NODES=40
GRAPH_MAX_API_CALLS=2
```

启用补充来源：

```ini
BASELINE_PROVIDERS=openalex,semantic_scholar,pubmed,core,serpapi
CORE_API_KEY=
SERPAPI_API_KEY=
SERPAPI_MAX_CALLS=2
```

CORE 只在 exploratory、开放获取要求或通用来源召回不足时调用；SerpAPI 还受单任务最大调用数保护。PubMed 只对生物医学、医药、临床 Query 或显式 PubMed/MEDLINE 请求启用。

缓存与预算：

```ini
BASELINE_PROVIDER_MAX_RETRIES=2
BASELINE_PROVIDER_MAX_CALLS=24
BASELINE_RECALL_THRESHOLD=60
BASELINE_CACHE_DIR=.cache/api
BASELINE_CACHE_TTL_SECONDS=86400
```

## 运行检索

```bash
python3 search.py \
  --query "Find ACL papers after 2023 on graph memory for LLM agents, excluding surveys"
```

指定输出目录：

```bash
python3 search.py \
  --query "寻找2023年以后基于图结构的大模型智能体长期记忆研究" \
  --output-dir outputs/graph_memory
```

每次检索生成：

```text
outputs/<时间戳>/reranker_top30.json
outputs/<时间戳>/reranker_top30.html
```

`rank_top30.json` 是唯一事实源，主要结构为：

```json
{
  "schema_version": "1.1",
  "schema_name": "reranker_top30.schema.json",
  "task": {"run_id": "run_xxx", "result_type": "weighted_final_top30"},
  "query_analysis": {},
  "retrieval_summary": {},
  "execution": {},
  "token_usage": {},
  "results": [],
  "graph": {"nodes": [], "edges": []},
  "warnings": []
}
```

Reranker 直接筛选最多 Top-30，随后固定 Python 公式计算最终排序，不再调用另一个模型。Top-30 是上限：候选不足时不会用不相关论文填充，但系统会先补跑剩余 query 和已启用的补充来源。每篇论文保留 `reranker_score`、`final_score`、四个分项、有效权重、加权贡献、venue 匹配等级、标识符、来源记录和各来源引用数。

最终得分定义为：

```text
FinalScore = 0.80 × R + 0.08 × T + 0.08 × C + 0.04 × V
R = Reranker 相关性分数
T = exp(-0.1 × max(0, 当前年份 - 发表年份))
C = log1p(引用数) / log1p(当前候选最大引用数)
V = CCF A/B/C → 1/0.5/0.2；JCR Q1/Q2/Q3/Q4 → 1/0.75/0.5/0.25
```

venue 映射位于 `resources/venue_rankings.json`。匹配优先级为来源 venue ID、ISSN-L/ISSN、规范化名称；覆盖率以存在正式 venue 的非预印本候选为分母，不把 arXiv 或缺失 venue 的论文计入。达到 `VENUE_MIN_COVERAGE`（默认 70%）时，少量缺失值用已知 venue 分数中位数填补；覆盖不足时禁用 V，并把 R/T/C 权重重归一化。JCR 数据需使用者依据合法授权自行补充，格式见 `resources/venue_rankings.local.example.json`，项目不内置或猜测付费排名数据。

## 单独生成可视化

```bash
python3 visualize.py outputs/graph_memory/reranker_top30.json
```

指定文件名：

```bash
python3 visualize.py outputs/graph_memory/reranker_top30.json \
  --output outputs/graph_memory/report.html
```

可视化脚本不依赖 Matplotlib，直接读取统一 JSON 并生成最终得分/相关性对照条形图、四项分数表、venue 等级、分阶段闭源/本地 Token 表、来源覆盖和可筛选多关系图谱。图谱支持 `CITES`、`SIMILAR_TO`、`AUTHOR_OF`、`PUBLISHED_IN` 和 `MATCHES`。

为已有旧版 JSON 补算最终得分，无需再次调用检索或模型 API：

```bash
python3 rescore.py outputs/旧运行/reranker_top30.json
```

默认生成 `weighted_top30.json` 和 `weighted_top30.html`。

## 直接 Token 统计

Query 解析和 Reranker 适配器直接读取服务商响应中的 `usage`，按 `run_id`、阶段、服务商和模型写入 SQLite，同时把本次汇总写入 JSON 的 `token_usage`：

```json
{
  "source": "direct_provider_responses",
  "input_tokens": 123,
  "output_tokens": 45,
  "total_tokens": 168,
  "calls": 2,
  "unreported_calls": 0,
  "by_stage": []
}
```

`by_stage` 中每项包含 `execution_backend=closed_api|local_model`，`by_execution_backend` 给出闭源 API 与本地模型汇总。搜索 API 调用单独计入 `search_api_calls`，不伪装成模型 Token。本地模型还应记录 tokenizer 统计、GPU 时间和峰值显存；当前 DashScope Qwen3 Reranker 属于闭源 API。

DashScope Reranker 如果只返回 `total_tokens`，输入和输出会保持为 0，`total_tokens` 仍按服务商原始值记录；若某次响应没有用量字段，`unreported_calls` 会增加，系统不会把估算值伪装成服务商统计值。

查看所有运行：

```bash
python3 usage_report.py
```

查看指定运行：

```bash
python3 usage_report.py --run-id run_xxx
```

## 流水线

```text
原始 Query
→ 确定性规则信号 + 单次结构化解析
→ 保守路由与来源选择
→ 多来源并行召回、缓存、重试和预算限制
→ 标识符优先去重
→ 显式硬约束过滤
→ 规则高召回粗排并截取候选
→ Qwen3 Reranker 直接筛选 Top-30
→ 相关性、时间、引用影响和 venue 的确定性加权排序
→ Top 结果的有界一跳引用补全 + 结果论文间确定性相似关系
→ 统一 JSON 校验
→ Python HTML 可视化
```

如果未配置 `DEEPSEEK_API_KEY`，系统使用本地 QueryPlan；如果选择 Qwen 但未配置 `DASHSCOPE_API_KEY` 或接口失败，系统会回退规则排序，并把原因写入 `warnings`，不会让整个检索任务失败。

## 批量评测

```bash
python3 eval.py --queries eval_queries.jsonl --output-dir outputs/eval
```

每个 Query 生成独立的 Top-30 JSON 与 HTML，汇总信息写入 `outputs/eval/summary.json`。
