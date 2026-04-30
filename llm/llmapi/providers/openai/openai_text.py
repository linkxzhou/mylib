"""OpenAI API 调用封装（原 myopenai/openai_text.py）"""
from typing import Any, Dict, List, Optional

from openai import OpenAI

from providers.openai.openai_base import OpenAIBase
from utils.log import logger


class OpenAITextAPI(OpenAIBase):
    def __init__(self) -> None:
        super().__init__()
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        self._chat = self.Chat(self.client)

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {"name": "openai/gpt-3.5-turbo",            "description": "OpenAI GPT-3.5 Turbo"},
            {"name": "openai/gpt-3.5-turbo-16k",        "description": "OpenAI GPT-3.5 Turbo 16K"},
            {"name": "openai/gpt-4",                    "description": "OpenAI GPT-4"},
            {"name": "openai/gpt-4-32k",                "description": "OpenAI GPT-4 32K"},
            {"name": "openai/gpt-4-turbo",              "description": "OpenAI GPT-4 Turbo"},
            {"name": "openai/gpt-4-vision-preview",     "description": "OpenAI 多模态模型"},
            {"name": "openai/gpt-4o",                   "description": "OpenAI GPT-4o"},
            {"name": "openai/gpt-4o-mini",              "description": "OpenAI GPT-4o Mini"},
            {"name": "openai/gpt-5",                    "description": "OpenAI GPT-5"},
            {"name": "openai/claude-3-haiku-20240307",  "description": "Claude 3 Haiku"},
            {"name": "openai/claude-3-5-sonnet-20241022","description": "Claude 3.5 Sonnet"},
            {"name": "openai/claude-3-7-sonnet-20250219","description": "Claude 3.7 Sonnet"},
            {"name": "openai/claude-4",                 "description": "Claude 4"},
        ]

    @property
    def chat(self):
        return self._chat

    class Chat:
        def __init__(self, client):
            self.client = client

        def create(
            self,
            messages: List[Dict[str, str]],
            model: str = "gpt-4o",
            temperature: Optional[float] = 0.6,
            top_p: Optional[float] = None,
            max_tokens: Optional[int] = None,
            stop: Optional[str] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            try:
                params = {"model": model, "messages": messages, **kwargs}
                params.pop("image", None)
                if temperature is not None:
                    params["temperature"] = temperature
                if top_p is not None:
                    params["top_p"] = top_p
                if max_tokens is not None:
                    params["max_tokens"] = max_tokens
                if stop is not None:
                    params["stop"] = stop

                logger.debug(f"OpenAI 请求参数: {params}")
                response = self.client.chat.completions.create(**params)

                message_obj = response.choices[0].message
                result_message: Dict[str, Any] = {"content": message_obj.content}

                if hasattr(message_obj, "tool_calls") and message_obj.tool_calls:
                    result_message["tool_calls"] = [
                        {
                            "id": tool.id,
                            "type": tool.type,
                            "function": {
                                "name": tool.function.name,
                                "arguments": tool.function.arguments,
                            },
                        }
                        for tool in message_obj.tool_calls
                    ]

                if hasattr(message_obj, "function_call") and message_obj.function_call:
                    result_message["function_call"] = {
                        "name": message_obj.function_call.name,
                        "arguments": message_obj.function_call.arguments,
                    }

                preview = str(result_message.get("content", ""))[:100]
                logger.info(f"OpenAI 响应: {preview}...")
                return {"choices": [{"message": result_message}]}

            except Exception as e:
                error_msg = f"OpenAI API 调用失败: {e}"
                logger.error(error_msg)
                return {"error": error_msg}
