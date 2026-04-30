"""Reranker 工厂"""
from typing import Any, Dict, Optional

from utils.log import logger

SUPPORTED_RERANKERS: Dict[str, Any] = {}


def _build_reranker_registry() -> Dict[str, Any]:
    registry: Dict[str, Any] = {}
    try:
        from providers.huggingface.huggingface_reranker import HuggingFaceRerankerAPI
        registry["huggingface"] = HuggingFaceRerankerAPI
    except Exception as e:
        logger.warning(f"HuggingFace Reranker 不可用: {e}")
    return registry


class RerankerFactory:
    _instances: Dict[str, Any] = {}

    @classmethod
    def create(cls, reranker_type: str = "huggingface", **kwargs) -> Any:
        t = (reranker_type or "").lower().strip()
        if t in cls._instances:
            return cls._instances[t]

        global SUPPORTED_RERANKERS
        if not SUPPORTED_RERANKERS:
            SUPPORTED_RERANKERS = _build_reranker_registry()

        reranker_class = SUPPORTED_RERANKERS.get(t)
        if not reranker_class:
            raise ValueError(
                f"不支持的 Reranker 类型: {reranker_type}，"
                f"支持: {list(SUPPORTED_RERANKERS.keys())}"
            )

        instance = reranker_class(**kwargs)
        cls._instances[t] = instance
        return instance
