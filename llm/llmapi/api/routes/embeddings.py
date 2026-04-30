"""POST /v1/embeddings"""
from typing import List, Union

from fastapi import APIRouter, HTTPException

from api.schemas.embeddings import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    UsageInfo,
)
from core.embedding_factory import EmbeddingFactory
from utils.log import logger
from utils.text import split_model_name

router = APIRouter()


def _resolve_embedding(model: str):
    """根据 model 名解析 embedding_type 和 model_path"""
    provider, model_path = split_model_name(model)
    embedding_type = provider or "huggingface"
    return embedding_type, model_path


@router.post("/v1/embeddings", response_model=EmbeddingResponse)
async def embeddings(request: EmbeddingRequest):
    embedding_type, model_path = _resolve_embedding(request.model)

    try:
        embedding = EmbeddingFactory.create(
            embedding_type=embedding_type,
            model_path=model_path,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding 初始化失败: {e}")

    inputs: List[str] = (
        [request.input] if isinstance(request.input, str) else request.input
    )

    try:
        vectors = embedding.embed_documents(inputs)
    except Exception as e:
        logger.error(f"Embedding 计算失败: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding 计算失败: {e}")

    data = [
        EmbeddingData(index=i, embedding=vec)
        for i, vec in enumerate(vectors)
    ]
    total_tokens = sum(len(t.split()) for t in inputs)
    return EmbeddingResponse(
        model=request.model,
        data=data,
        usage=UsageInfo(prompt_tokens=total_tokens, total_tokens=total_tokens),
    )
