"""Embedding 工厂（支持 huggingface / openai / siliconflow）"""
from typing import Any, Dict, Optional

from core.base import BaseEmbedding
from utils.log import logger

# 已注册的 Embedding Provider（懒加载）
SUPPORTED_EMBEDDINGS: Dict[str, Any] = {}


def _build_embedding_registry() -> Dict[str, Any]:
    registry: Dict[str, Any] = {}

    try:
        from providers.huggingface.huggingface_embedding import HuggingFaceEmbedding
        registry["huggingface"] = HuggingFaceEmbedding
    except Exception as e:
        logger.warning(f"HuggingFace Embedding 不可用: {e}")

    try:
        from providers.openai.openai_embedding import OpenAIEmbedding
        registry["openai"] = OpenAIEmbedding
    except Exception as e:
        logger.warning(f"OpenAI Embedding 不可用: {e}")

    try:
        from providers.siliconflow.siliconflow_embedding import SiliconFlowEmbedding
        registry["siliconflow"] = SiliconFlowEmbedding
    except Exception as e:
        logger.warning(f"SiliconFlow Embedding 不可用: {e}")

    return registry


class EmbeddingFactory:
    """Embedding 工厂，按 embedding_type 实例级缓存"""

    def __init__(self):
        self._instances: Dict[str, BaseEmbedding] = {}

    def create(
        self,
        embedding_type: str = "huggingface",
        **kwargs,
    ) -> BaseEmbedding:
        t = (embedding_type or "").lower().strip()
        if t in self._instances:
            return self._instances[t]

        global SUPPORTED_EMBEDDINGS
        if not SUPPORTED_EMBEDDINGS:
            SUPPORTED_EMBEDDINGS = _build_embedding_registry()

        embedding_class = SUPPORTED_EMBEDDINGS.get(t)
        if not embedding_class:
            raise ValueError(
                f"不支持的 Embedding 类型: {embedding_type}，"
                f"支持: {list(SUPPORTED_EMBEDDINGS.keys())}"
            )

        instance = embedding_class(**kwargs)
        self._instances[t] = instance
        logger.info(f"EmbeddingFactory: 创建 {t} 实例")
        return instance

    @staticmethod
    def list_supported() -> list:
        """返回当前可用的 Embedding Provider 列表"""
        global SUPPORTED_EMBEDDINGS
        if not SUPPORTED_EMBEDDINGS:
            SUPPORTED_EMBEDDINGS = _build_embedding_registry()
        return list(SUPPORTED_EMBEDDINGS.keys())
