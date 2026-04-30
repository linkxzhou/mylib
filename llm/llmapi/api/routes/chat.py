"""POST /v1/chat/completions（支持流式 SSE）"""
import json
import time
import uuid
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from api.schemas.chat import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    DeltaMessage,
    StreamChoice,
    UsageInfo,
)
from api.utils import resolve_provider, build_messages
from core.llm_factory import LLMFactory, LLMChatAdapter
from utils.log import logger

router = APIRouter()
_factory = LLMFactory()


def _parse_provider_model(request: ChatCompletionRequest):
    """从请求中解析 provider 和 model_name"""
    provider = request.provider
    model = request.model
    if not provider:
        # 按 model 名前缀路由：如 "openai/gpt-4o" → provider=openai, model=gpt-4o
        if "/" in model:
            parts = model.split("/", 1)
            provider = parts[0]
            model = parts[1]
        else:
            provider = "openai"  # 默认
    return provider, model


@router.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    provider, model_name = _parse_provider_model(request)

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

    # 转换消息格式
    messages: List[Dict] = []
    system_content = None
    for msg in request.messages:
        if msg.role == "system":
            system_content = msg.content if isinstance(msg.content, str) else ""
        else:
            content = msg.content
            if isinstance(content, list):
                # 取第一个 text part 作为简单文本
                content = " ".join(
                    p.text for p in content if p.type == "text" and p.text
                )
            messages.append({"role": msg.role, "content": content or ""})

    if system_content:
        adapter.appendSystemInfo(system_content)

    # 工具列表
    tools = None
    if request.tools:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.function.name,
                    "description": t.function.description or "",
                    "parameters": t.function.parameters or {},
                },
            }
            for t in request.tools
        ]

    if request.stream:
        return StreamingResponse(
            _stream_chat(adapter, messages, tools, request.model),
            media_type="text/event-stream",
        )

    # 非流式
    if tools:
        resp_obj = adapter.chat_with_tools(
            prompt=messages[-1]["content"] if messages else "",
            messages=messages[:-1] if len(messages) > 1 else [],
            tools=tools,
        )
        # 转换为 OpenAI 格式
        content_text = None
        tool_calls_out = None
        finish_reason = "stop"
        for block in resp_obj.content:
            if block.type == "text":
                content_text = block.text
            elif block.type == "tool_use":
                if tool_calls_out is None:
                    tool_calls_out = []
                tool_calls_out.append({
                    "id": block.id,
                    "type": "function",
                    "function": {"name": block.name, "arguments": json.dumps(block.input, ensure_ascii=False)},
                })
        if tool_calls_out:
            finish_reason = "tool_calls"
        return ChatCompletionResponse(
            model=request.model,
            choices=[
                Choice(
                    message=ChoiceMessage(
                        content=content_text,
                        tool_calls=tool_calls_out,
                    ),
                    finish_reason=finish_reason,
                )
            ],
        )
    else:
        prompt = messages[-1]["content"] if messages else ""
        hist = messages[:-1] if len(messages) > 1 else None
        success, text = adapter.chat(prompt=prompt, messages=hist)
        if not success:
            raise HTTPException(status_code=500, detail=text)
        return ChatCompletionResponse(
            model=request.model,
            choices=[Choice(message=ChoiceMessage(content=text))],
        )


async def _stream_chat(
    adapter: LLMChatAdapter,
    messages: List[Dict],
    tools,
    model: str,
) -> AsyncGenerator[str, None]:
    """生成 SSE 流"""
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # 发送 role delta
    first_chunk = ChatCompletionChunk(
        id=chat_id,
        created=created,
        model=model,
        choices=[StreamChoice(delta=DeltaMessage(role="assistant"), finish_reason=None)],
    )
    yield f"data: {first_chunk.model_dump_json()}\n\n"

    # 目前底层不支持真流式，将完整响应切片发送
    prompt = messages[-1]["content"] if messages else ""
    hist = messages[:-1] if len(messages) > 1 else None
    success, text = adapter.chat(prompt=prompt, messages=hist)
    if not success:
        text = f"[ERROR] {text}"

    # 按字符切片模拟流式
    chunk_size = 8
    for i in range(0, len(text), chunk_size):
        piece = text[i : i + chunk_size]
        chunk = ChatCompletionChunk(
            id=chat_id,
            created=created,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(content=piece), finish_reason=None)],
        )
        yield f"data: {chunk.model_dump_json()}\n\n"

    # 结束 chunk
    end_chunk = ChatCompletionChunk(
        id=chat_id,
        created=created,
        model=model,
        choices=[StreamChoice(delta=DeltaMessage(), finish_reason="stop")],
    )
    yield f"data: {end_chunk.model_dump_json()}\n\n"
    yield "data: [DONE]\n\n"
