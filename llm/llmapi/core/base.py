"""核心基础类：BaseLLM, BaseEmbedding, BaseReranker, Chunk"""
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from utils.log import logger


# ---------------------------------------------------------------------------
# 数据块
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """文本块，携带可选的向量和元数据"""

    text: str
    embedding: Optional[np.ndarray] = None
    reference: str = ""
    metadata: dict = field(default_factory=dict)
    chunk_id: Optional[str] = None


# ---------------------------------------------------------------------------
# 强类型 Tool 响应块（替换旧版动态 type() 构造）
# ---------------------------------------------------------------------------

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
    """chat_with_tools 的统一响应对象"""

    content: List[Any] = field(default_factory=list)
    stop_reason: str = "end_turn"


# ---------------------------------------------------------------------------
# Embedding 基类
# ---------------------------------------------------------------------------

class BaseEmbedding:
    def __init__(self):
        self._dimension: Optional[int] = None

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_chunks(self, chunks: List[Chunk], batch_size: int = 2) -> List[Chunk]:
        texts = [c.text for c in chunks]
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

        embeddings: List[List[float]] = []
        for batch in tqdm(batches, desc="Embedding chunks"):
            batch_embeddings = self.embed_documents(batch)
            embeddings.extend(batch_embeddings)
            logger.info(f"Embedded {len(batch_embeddings)} chunks in batch")

        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        return chunks

    def dimension(self) -> int:
        if self._dimension is None:
            sample = self.embed_query("dimension_test")
            self._dimension = len(sample)
        return self._dimension


# ---------------------------------------------------------------------------
# Reranker 基类
# ---------------------------------------------------------------------------

class BaseReranker:
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        with_score: bool = False,
    ) -> List[Any]:
        raise NotImplementedError
