"""POST /v1/completions（Legacy Text Completions）"""
from typing import Dict, List

from fastapi import APIRouter, HTTPException

from api.schemas.completions import (
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
)
from core.llm_factory import LLMFactory, LLMChatAdapter
from utils.log import logger

router = APIRouter()
_factory = LLMFactory()


def _parse_provider_model(model: str, provider: str = None):
    if not provider and "/" in model:
        parts = model.split("/", 1)
        return parts[0], parts[1]
    return provider or "openai", model


@router.post("/v1/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    provider, model_name = _parse_provider_model(request.model, request.provider)

    try:
        llm = _factory.create(
            model_type=provider,
            model_name=model_name,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    adapter = LLMChatAdapter(llm)

    prompts: List[str] = (
        [request.prompt] if isinstance(request.prompt, str) else request.prompt
    )
    choices = []
    for i, prompt in enumerate(prompts):
        success, text = adapter.chat(prompt=prompt)
        if not success:
            raise HTTPException(status_code=500, detail=text)
        choices.append(CompletionChoice(index=i, text=text))

    return CompletionResponse(model=request.model, choices=choices)
