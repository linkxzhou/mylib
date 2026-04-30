# LLM API 项目优化计划

## 一、现状分析（重构前）

### 1.1 原始目录结构

```
llmapi/
├── __init__.py                  # 空文件，未导出任何内容
├── llm_factory.py               # LLM 工厂 + LLMChatAdapter（核心入口）
├── embedding_factory.py         # Embedding 工厂
├── reranker_factory.py          # Reranker 工厂
├── get_model_list.py            # 模型列表 + SUPPORTED_MODELS 字典
├── llm_rml_tests.py             # 测试文件（散落在根目录）
├── requirements.txt
├── readme.md
│
├── myopenai/                    # OpenAI 适配器
├── qianfan/                     # 百度千帆适配器
├── qwen/                        # 阿里通义千问适配器
├── zhipu/                       # 智谱 AI 适配器
├── myollama/                    # Ollama 适配器
├── siliconflow/                 # SiliconFlow 适配器
├── myhuggingface/               # HuggingFace 适配器（LLM + Embedding + Reranker）
│
├── util/                        # 工具模块
│   ├── base.py                  # BaseEmbedding / Chunk 基类
│   ├── cache.py                 # 缓存工具
│   ├── llm_plugin.py            # 插件系统
│   ├── llm_utils.py             # LLM 响应处理工具
│   ├── mylog.py                 # 日志
│   ├── util.py                  # 通用工具
│   ├── web_crawler.py           # 网页爬取
│   ├── duckduckgo.py            # 搜索工具
│   ├── rlm.py / rlm_prompts.py / rlm_repl.py / rlm_utils.py  # RLM REPL 功能
│
└── miniagent/                   # Mini Agent 实现
    ├── v0_bash.py ~ v4_skills.py # 版本迭代文件
    └── utils.py / skills/
```

### 1.2 已解决的问题

| 类别 | 问题描述 | 状态 |
|------|---------|------|
| **目录结构** | 根目录职责混乱：`get_model_list.py` 同时承担注册表和查询功能 | ✅ 已迁移至 `core/registry.py` |
| **目录结构** | `__init__.py` 为空，外部无法直接导入 | ✅ 已完善，导出核心公共 API |
| **目录结构** | 各 Provider 目录命名不统一（有的加 `my` 前缀） | ✅ 统一迁移至 `providers/`，去掉前缀 |
| **目录结构** | `util/` 混杂了基础类、插件、日志等，职责不清 | ✅ 拆分为 `core/` + `utils/`，`util/` 保留为兼容垫片 |
| **目录结构** | `miniagent/` 版本迭代文件残留 | ✅ 整合至 `agent/`，旧目录已删除 |
| **目录结构** | 测试文件散落根目录 | ✅ 统一迁移至 `tests/` |
| **API 层** | 缺少 `api/` 模块（未实现） | ✅ 已实现完整 FastAPI 接口 |
| **API 层** | `EmbeddingFactory` 只支持 HuggingFace | ✅ 已新增 OpenAI / SiliconFlow Embedding |
| **接口设计** | `chat_with_tools` 用 `type()` 动态创建伪对象 | ✅ 已改用 `TextBlock`/`ToolUseBlock` dataclass |
| **接口设计** | `LLMFactory` 使用进程级全局缓存 | ✅ 已改为实例级缓存 |
| **依赖** | `requirements.txt` 包含重型依赖，未做可选分组 | ✅ 已拆分为 `requirements.txt` + `requirements-extra.txt` |
| **文档** | 各 Provider `readme.md` 均为空文件 | ⚠️ 待补充 |

---

## 二、当前目录结构

```
llmapi/
├── __init__.py                  # 导出核心公共 API
├── plan.md                      # 本文件
├── README.md
├── requirements.txt             # 核心依赖（轻量）
├── requirements-extra.txt       # 可选重型依赖（huggingface/crawl4ai等）
│
├── providers/                   # 统一命名：各 LLM/Embedding Provider
│   ├── __init__.py
│   ├── openai/                  # 原 myopenai（含 openai_embedding.py）
│   ├── qianfan/                 # 百度千帆
│   ├── qwen/                    # 阿里通义千问
│   ├── zhipu/                   # 智谱 AI
│   ├── ollama/                  # 原 myollama
│   ├── siliconflow/             # 含 siliconflow_embedding.py
│   └── huggingface/             # 原 myhuggingface
│
├── core/                        # 核心抽象 & 工厂
│   ├── __init__.py
│   ├── base.py                  # BaseLLM, BaseEmbedding, BaseReranker, Chunk, LLMResponse
│   ├── registry.py              # SUPPORTED_MODELS 注册表（原 get_model_list.py）
│   ├── llm_factory.py           # LLMFactory + LLMChatAdapter
│   ├── embedding_factory.py     # EmbeddingFactory（支持 huggingface/openai/siliconflow）
│   ├── reranker_factory.py      # RerankerFactory
│   └── plugin.py                # Plugin 插件系统（原 util/llm_plugin.py）
│
├── api/                         # OpenAI 兼容 REST API（FastAPI）
│   ├── __init__.py
│   ├── server.py                # FastAPI app 入口
│   ├── utils.py                 # 公共工具函数
│   ├── routes/
│   │   ├── chat.py              # POST /v1/chat/completions（含 SSE 流式）
│   │   ├── completions.py       # POST /v1/completions
│   │   ├── embeddings.py        # POST /v1/embeddings
│   │   ├── rerank.py            # POST /v1/rerank
│   │   └── models.py            # GET /v1/models, GET /health
│   └── schemas/
│       ├── chat.py              # ChatCompletionRequest/Response
│       ├── completions.py       # CompletionRequest/Response
│       ├── embeddings.py        # EmbeddingRequest/Response
│       └── rerank.py            # RerankRequest/Response
│
├── utils/                       # 纯工具函数（无业务逻辑）
│   ├── __init__.py
│   ├── log.py                   # 日志（原 mylog.py）
│   ├── cache.py                 # 缓存工具
│   ├── text.py                  # 文本处理工具（原 util.py + llm_utils.py）
│   ├── web_crawler.py           # 网页爬取
│   └── search.py                # 搜索工具（原 duckduckgo.py）
│
├── agent/                       # Mini Agent（整合 miniagent/）
│   ├── __init__.py
│   └── skills/                  # Agent 技能定义
│
├── util/                        # ⚠️ 向后兼容垫片（勿删除，待废弃）
│   ├── mylog.py → utils.log
│   ├── base.py → core.base
│   ├── cache.py → utils.cache
│   ├── llm_plugin.py → core.plugin
│   ├── llm_utils.py → utils.text
│   ├── util.py → utils.text
│   ├── web_crawler.py → utils.web_crawler
│   ├── duckduckgo.py → utils.search
│   └── rlm*.py（RLM REPL，暂未迁移）
│
└── tests/                       # 统一测试目录
    ├── test_llm_factory.py
    ├── test_api.py
    └── test_utils.py
```

---

## 三、API 模块设计

### 3.1 接口清单

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| GET | `/v1/models` | 列出所有可用模型 |
| POST | `/v1/chat/completions` | Chat 对话（OpenAI 兼容，支持 SSE 流式 + 工具调用） |
| POST | `/v1/completions` | Legacy 文本补全 |
| POST | `/v1/embeddings` | 向量化接口 |
| POST | `/v1/rerank` | 文档重排序 |

### 3.2 启动方式

```bash
uvicorn api.server:app --host 0.0.0.0 --port 18089 --reload
```

### 3.3 Chat Completions 请求示例

```json
POST /v1/chat/completions
{
  "model": "gpt-4o",
  "provider": "openai",
  "messages": [
    {"role": "system", "content": "你是一个有帮助的助手"},
    {"role": "user", "content": "介绍一下量子计算"}
  ],
  "temperature": 0.7,
  "stream": false,
  "tools": [...]
}
```

---

## 四、核心接口设计

### 4.1 强类型响应对象

```python
@dataclass
class TextBlock:
    type: str = "text"
    text: str = ""

@dataclass
class ToolUseBlock:
    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)

@dataclass
class LLMResponse:
    content: List[Any] = field(default_factory=list)
    stop_reason: str = "end_turn"
```

### 4.2 EmbeddingFactory 支持多 Provider

```python
SUPPORTED_EMBEDDINGS = {
    "huggingface": HuggingFaceEmbedding,
    "openai":      OpenAIEmbedding,      # text-embedding-3-small/large
    "siliconflow": SiliconFlowEmbedding, # BAAI/bge-m3 等
}
```

### 4.3 依赖分组

```
# requirements.txt（核心，轻量）
pydantic>=2.7.0
requests>=2.31.0
httpx>=0.27.0
openai>=1.51.0
langchain>=0.2.11
langchain-core>=0.2.38
fastapi>=0.115.0
uvicorn>=0.30.0

# requirements-extra.txt（可选重型依赖）
transformers>=4.44.0
torch>=2.0.0
duckduckgo-search>=5.3.1
crawl4ai>=0.4.24
pillow>=10.4.0
numpy>=1.26.4
tqdm>=4.66.4
```

---

## 五、实施计划

### Phase 1：目录重构 + 基础整理 ✅ 已完成

- [x] 创建 `providers/` 目录，将各 Provider 模块平移（openai/ollama 去掉 my 前缀）
- [x] 创建 `core/` 目录，整合 `base.py`、`llm_factory.py`、`embedding_factory.py`、`reranker_factory.py`、`get_model_list.py` → `registry.py`
- [x] 创建 `utils/` 目录，整理工具函数（`util/` → `utils/`，文件重命名）
- [x] 整理 `miniagent/` → `agent/`（版本文件重命名，旧目录已删除）
- [x] 创建 `tests/` 目录，将测试文件归类
- [x] 完善根目录 `__init__.py`，导出 `LLMFactory`、`EmbeddingFactory`、`RerankerFactory`、`LLMChatAdapter`
- [x] 补充 `requirements-extra.txt`，将重型依赖移出主文件
- [x] 清理旧目录（myopenai/myollama/myhuggingface/qianfan/qwen/zhipu/siliconflow/miniagent）
- [x] 清理根目录散落文件（llm_factory.py/embedding_factory.py/reranker_factory.py/get_model_list.py/llm_rml_tests.py）

### Phase 2：API 模块实现 ✅ 已完成

- [x] 搭建 `api/` 基础结构（FastAPI app + 路由注册）
- [x] 实现 `GET /health` 和 `GET /v1/models`
- [x] 实现 `POST /v1/chat/completions`（含流式 SSE 输出）
- [x] 实现 `POST /v1/completions`
- [x] 实现 `POST /v1/embeddings`
- [x] 实现 `POST /v1/rerank`
- [x] 添加统一错误处理中间件和请求日志
- [x] 补充 Pydantic Schema（完整请求/响应模型）

### Phase 3：接口质量提升 ✅ 已完成

- [x] 用 `dataclass` 替换 `LLMChatAdapter` 中的动态 `type()` 构造（TextBlock/ToolUseBlock）
- [x] `LLMFactory` 缓存改为实例级别（避免全局状态污染）
- [x] `EmbeddingFactory` 新增 openai / siliconflow 适配器
- [x] 所有 Provider `class Config` → `model_config = ConfigDict(...)` (Pydantic v2)
- [x] 补充测试用例（test_llm_factory.py / test_api.py / test_utils.py）

---

## 六、向后兼容策略

- 根目录 `__init__.py` 导出所有核心 API，外部用法不变
- `util/` 模块保留为兼容垫片（加 `DeprecationWarning`），待所有内部引用切换完毕后再删除
- `util/rlm*.py`（RLM REPL 功能）暂未迁移，保留在原位

---

## 七、待办事项

- [ ] 为各 Provider `readme.md` 补充基本使用说明
- [ ] `util/rlm*.py` 评估是否需要迁移至独立模块或删除
- [ ] `agent/` 模块补充 bash_agent / basic_agent 等具体实现文件
- [ ] 添加 `test_embedding.py` 和 `test_reranker.py` 测试用例
