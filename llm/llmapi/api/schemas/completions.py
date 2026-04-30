"""Legacy Text Completions Schema"""
import time
import uuid
from typing import List, Optional, Union

from pydantic import BaseModel, Field


class CompletionRequest(BaseModel):
    model: str
    provider: Optional[str] = None
    prompt: Union[str, List[str]]
    temperature: Optional[float] = Field(default=0.7, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=256, gt=0)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    n: int = 1
    user: Optional[str] = None


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: Optional[str] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex[:8]}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)
