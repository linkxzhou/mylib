"""HuggingFace Embedding（原 myhuggingface/huggingface_embedding.py）"""
from typing import Any, Dict, List, Optional

from core.base import BaseEmbedding
from providers.huggingface.huggingface_base import HuggingFaceBase
from utils.log import logger


class HuggingFaceEmbedding(BaseEmbedding, HuggingFaceBase):
    def __init__(
        self,
        model_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        use_auth_token: Optional[str] = None,
        max_length: int = None,
        encode_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not model_path:
            model_path = "jinaai/jina-embeddings-v3"

        self.model_path = model_path
        BaseEmbedding.__init__(self)
        HuggingFaceBase.__init__(self, model_path, cache_dir, device, use_auth_token)

        self.max_length = max_length
        from langchain_community.embeddings import HuggingFaceEmbeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_path,
            model_kwargs={"device": device, "trust_remote_code": True},
            encode_kwargs={"normalize_embeddings": True},
        )

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {"name": "huggingface/jinaai/jina-embeddings-v2-base-code", "description": "Jina v2 Code (768d)", "dimension": 768},
            {"name": "huggingface/jinaai/jina-embeddings-v3",           "description": "Jina v3 (1024d)", "dimension": 1024},
            {"name": "huggingface/BAAI/bge-m3",                         "description": "BGE-M3 多语言 (1024d)", "dimension": 1024},
        ]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)
