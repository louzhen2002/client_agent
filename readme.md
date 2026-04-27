# IT 内部客服智能体

基于 LangGraph + DeepSeek 构建的公司内部 IT 支持智能体，支持文档检索、VPN 状态查询、邮件发送等工具调用，具备完整的可观测性（LangSmith）、工程稳定性（重试/熔断/限流/降级）及 HTTP 服务化能力。

---

## 功能特性

- **智能对话**：理解自然语言问题，自主决策调用工具
- **文档检索**：基于向量数据库检索内部客服手册（RAG）
- **VPN 状态查询**：查询用户 VPN 状态，模拟不稳定 API 并内置重试/熔断
- **邮件发送**：自动发送结果到用户邮箱
- **可观测性**：集成 LangSmith，完整记录每次调用的 Trace、工具调用序列、耗时、Token 用量
- **工程稳定性**：
  - 重试机制（tenacity）：指数退避，最多 3 次
  - 熔断机制（circuitbreaker）：连续 3 次失败后熔断 30 秒
  - 限流机制：每分钟每用户最多 5 次 LLM 调用
  - 降级机制：主智能体失败时自动切换规则匹配或静态回复
- **HTTP 服务化**：基于 FastAPI 提供 `/chat` 和 `/chat/stream` 接口

---

## 项目结构
.
├── agent.py # 智能体核心（LangGraph 图定义、节点、工具）
├── main.py # FastAPI 服务入口
├── fallback.py # 降级策略（规则匹配 + 静态回复）
├── rate_limiter.py # 限流器（内存存储，每分钟限制调用次数）
├── client_vector_store.py # 向量存储（懒加载单例，BAAI/bge-large-zh-v1.5）
├── users.py # 获取当前用户（测试用）
├── test/
│ ├── evaluation_case.json # 10 个评估用例
│ ├── evaluate.py # 手工评估脚本
│ ├── test_retry.py # 重试/熔断测试
│ ├── test_rate_limit.py # 限流测试
│ └── import_to_langsmith.py # 导入数据集到 LangSmith
├── log/
│ └── retry.log # 重试日志
├── innerdoc/
│ └── 不器智能客服手册.docx # 内部文档源文件
├── .env # 环境变量（不提交）
├── requirements.txt # 依赖列表
└── README.md # 本文件

---

## 快速开始

### 1. 环境要求

- Python 3.12+
- DeepSeek API Key
- LangSmith API Key（可选，用于可观测性）

### 2. 配置环境变量
# LangSmith 配置（可选）
LANGSMITH_API_KEY=lsv2_pt_xxxx
LANGSMITH_TRACING_V2=true
LANGSMITH_PROJECT=it-support-agent

# DeepSeek 配置（如需通过环境变量）
DEEPSEEK_API_KEY=sk-xxxx

### 3. 准备向量数据库
将内部文档 innerdoc/不器智能客服手册.docx 转换为向量存储（首次运行 agent.py 时会自动创建）。

### 4. 运行智能体（命令行交互）
python agent.py

## 已知问题与待优化项
- 工具调用序列记录（通过 state.tool_calls）
- 重试/熔断/限流/降级
- LangSmith 可观测性
- 并发工具调用（asyncio.gather）待实现
- 限流器应移至 API 网关层，而非智能体内部
- 同步/异步调用混用（主程序仍用 invoke）