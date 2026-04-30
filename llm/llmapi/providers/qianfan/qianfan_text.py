"""百度千帆 API 封装（原 qianfan/qianfan_text.py）"""
import json
from typing import Any, Dict, List, Optional

import requests

from providers.qianfan.qianfan_base import QianFanBaseAPI
from utils.log import logger
from utils.text import image_to_base64


class QianFanTextAPI(QianFanBaseAPI):
    class Chat:
        def __init__(self, api: "QianFanTextAPI"):
            self.api = api

        def create(
            self,
            model: str,
            messages: List[Dict[str, str]],
            temperature: Optional[float] = 0.6,
            top_p: Optional[float] = 0.9,
            max_tokens: Optional[int] = None,
            stop: Optional[str] = None,
            image: Optional[str] = None,
            **kwargs,
        ) -> Dict[str, Any]:
            if image is not None:
                image_prompt = image_to_base64(image)
                new_messages = []
                for msg in messages:
                    if msg["role"] == "user":
                        new_messages.append({
                            "role": "user",
                            "content": [
                                {"type": "text", "text": msg["content"]},
                                {"type": "image_url", "image_url": {"url": image_prompt}},
                            ],
                        })
                    else:
                        new_messages.append(msg)
                messages = new_messages

            data: Dict[str, Any] = {"model": model, "messages": messages}
            if temperature is not None:
                data["temperature"] = temperature
            if top_p is not None:
                data["top_p"] = top_p
            if max_tokens is not None:
                data["max_tokens"] = max_tokens
            if stop:
                data["stop"] = stop

            logger.info(f"千帆 url: {self.api.base_url}")
            logger.debug(f"千帆请求: {json.dumps(data, ensure_ascii=False, indent=2)}")
            response = requests.post(
                self.api.base_url, headers=self.api.headers, json=data
            )
            if response.status_code != 200:
                return {"error": response.text}
            return response.json()

    @property
    def chat(self) -> "QianFanTextAPI.Chat":
        return self.Chat(self)
