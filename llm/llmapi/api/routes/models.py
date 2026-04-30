"""GET /health 和 GET /v1/models"""
import time
from typing import Any, Dict, List

from fastapi import APIRouter
from pydantic import BaseModel

from core.registry import get_text_model_list

router = APIRouter()


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "llmapi"


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelInfo]


@router.get("/health")
async def health():
    return {"status": "ok", "timestamp": int(time.time())}


@router.get("/v1/models", response_model=ModelList)
async def list_models():
    """列出所有 Provider 的可用模型"""
    models = get_text_model_list()
    now = int(time.time())
    return ModelList(
        data=[
            ModelInfo(
                id=m.get("name", "unknown"),
                owned_by=m.get("name", "unknown").split("/")[0] if "/" in m.get("name", "") else "llmapi",
                created=now,
            )
            for m in models
        ]
    )
