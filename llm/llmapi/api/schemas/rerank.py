"""Rerank Schema"""
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel


class DocumentInput(BaseModel):
    text: Optional[str] = None
    content: Optional[str] = None  # 兼容两种字段名

    def get_text(self) -> str:
        return self.text or self.content or ""


class RerankRequest(BaseModel):
    query: str
    documents: List[Union[str, DocumentInput]]
    model: str = "huggingface/jinaai/jina-reranker-v2-base-multilingual"
    top_k: Optional[int] = None
    with_score: bool = False


class RerankResult(BaseModel):
    index: int
    document: str
    score: Optional[float] = None


class RerankResponse(BaseModel):
    model: str
    results: List[RerankResult]
