"""通义千问 API 封装（原 qwen/qwen_text.py）"""
from typing import Any, Dict, List, Optional

from openai import OpenAI

from providers.qwen.qwen_base import QwenBase
from utils.log import logger


class QwenTextAPI(QwenBase):
    def __init__(self) -> None:
        super().__init__()
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        self._chat = self.Chat(self.client)

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {"name": "qwen/qwen-plus",              "description": "通义千问 Plus"},
            {"name": "qwen/qwen-coder-plus",         "description": "通义千问 Coder Plus"},
            {"name": "qwen/qwen-max-2025-01-25",     "description": "通义千问 Max（最新）"},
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
            model: str = "qwen-turbo",
            temperature: Optional[float] = 0.6,
            top_p: Optional[float] = 0.9,
            max_tokens: Optional[int] = None,
            stop: Optional[str] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            try:
                if "/" in model:
                    model = model.split("/")[-1]
                params = {"model": model, "messages": messages, **kwargs}
                if temperature is not None:
                    params["temperature"] = temperature
                if top_p is not None:
                    params["top_p"] = top_p
                if max_tokens is not None:
                    params["max_tokens"] = max_tokens
                if stop is not None:
                    params["stop"] = stop

                logger.debug(f"通义千问请求: {params}")
                response = self.client.chat.completions.create(**params)

                message_data: Dict[str, Any] = {
                    "content": response.choices[0].message.content
                }
                if response.choices[0].message.tool_calls:
                    message_data["tool_calls"] = [
                        tc.model_dump() if hasattr(tc, "model_dump") else tc.dict()
                        for tc in response.choices[0].message.tool_calls
                    ]
                result = {"choices": [{"message": message_data}]}
                logger.info(f"通义千问响应: {str(message_data.get('content', ''))[:100]}...")
                return result
            except Exception as e:
                error_msg = f"通义千问 API 调用失败: {e}"
                logger.error(error_msg)
                return {"error": error_msg}
