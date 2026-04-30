"""POST /v1/rerank"""
from typing import List

from fastapi import APIRouter, HTTPException

from api.schemas.rerank import (
    DocumentInput,
    RerankRequest,
    RerankResponse,
    RerankResult,
)
from core.reranker_factory import RerankerFactory
from utils.log import logger
from utils.text import split_model_name

router = APIRouter()


def _resolve_reranker(model: str):
    provider, model_path = split_model_name(model)
    return provider or "huggingface", model_path


@router.post("/v1/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest):
    reranker_type, model_path = _resolve_reranker(request.model)

    try:
        reranker = RerankerFactory.create(
            reranker_type=reranker_type,
            model_path=model_path,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reranker 初始化失败: {e}")

    # 统一文档列表为字符串
    docs: List[str] = []
    for doc in request.documents:
        if isinstance(doc, str):
            docs.append(doc)
        elif isinstance(doc, DocumentInput):
            docs.append(doc.get_text())
        elif isinstance(doc, dict):
            docs.append(doc.get("text") or doc.get("content") or "")
        else:
            docs.append(str(doc))

    try:
        results = reranker.rerank(
            query=request.query,
            documents=docs,
            top_k=request.top_k,
            with_score=request.with_score,
        )
    except Exception as e:
        logger.error(f"Reranker 执行失败: {e}")
        raise HTTPException(status_code=500, detail=f"Reranker 执行失败: {e}")

    rerank_results: List[RerankResult] = []
    for i, item in enumerate(results):
        if isinstance(item, tuple):
            doc_text, score = item
            rerank_results.append(RerankResult(index=i, document=doc_text, score=float(score)))
        else:
            rerank_results.append(RerankResult(index=i, document=str(item)))

    return RerankResponse(model=request.model, results=rerank_results)
