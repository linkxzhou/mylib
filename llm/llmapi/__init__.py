"""llmapi - 统一多 Provider LLM API 框架

快速开始：
    from llmapi.core import LLMFactory, LLMChatAdapter

    factory = LLMFactory()
    llm = factory.create(model_type="openai", model_name="gpt-4o")
    adapter = LLMChatAdapter(llm)
    ok, response = adapter.chat("你好")

启动 API 服务：
    uvicorn llmapi.api.server:app --host 0.0.0.0 --port 18089
"""

from core.llm_factory import LLMFactory, LLMChatAdapter, create_llm
from core.embedding_factory import EmbeddingFactory
from core.reranker_factory import RerankerFactory
from core.base import Chunk, BaseEmbedding, BaseReranker, LLMResponse, TextBlock, ToolUseBlock

__all__ = [
    "LLMFactory",
    "LLMChatAdapter",
    "create_llm",
    "EmbeddingFactory",
    "RerankerFactory",
    "Chunk",
    "BaseEmbedding",
    "BaseReranker",
    "LLMResponse",
    "TextBlock",
    "ToolUseBlock",
]
