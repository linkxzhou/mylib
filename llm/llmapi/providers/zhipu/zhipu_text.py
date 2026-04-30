"""智谱 AI API 封装（原 zhipu/zhipu_text.py）"""
import base64
import io
import json
from typing import Any, Dict, Generator, List, Optional

import requests

from providers.zhipu.zhipu_base import ZhipuBaseAPI
from utils.log import logger


class ZhipuTextAPI(ZhipuBaseAPI):
    def __init__(self):
        super().__init__()
        self.base_url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def get_model_list(self) -> List[Dict[str, Any]]:
        return [
            {"name": "zhipu/glm-4-flash",  "description": "GLM-4 Flash（免费）"},
            {"name": "zhipu/glm-4v-flash", "description": "GLM-4v Flash 多模态（免费）"},
            {"name": "zhipu/glm-4-plus",   "description": "GLM-4 Plus"},
            {"name": "zhipu/glm-4",        "description": "GLM-4 标准版"},
            {"name": "zhipu/glm-4-air",    "description": "GLM-4 Air 轻量版"},
            {"name": "zhipu/glm-4-long",   "description": "GLM-4 长文本版"},
            {"name": "zhipu/glm-4v",       "description": "GLM-4V 多模态"},
        ]

    @staticmethod
    def image_to_base64(image) -> Optional[str]:
        if image is None:
            return None
        if isinstance(image, str):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def _post(self, data: Dict[str, Any], stream: bool = False):
        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=data,
                timeout=(5, 600),
                stream=stream,
            )
            response.raise_for_status()
            if stream:
                return self._handle_stream_response(response)
            return response.json()
        except requests.exceptions.HTTPError as e:
            codes = {400: "请求格式有误", 401: "鉴权失败", 429: "并发超限", 500: "内部错误"}
            return {"error": codes.get(response.status_code, str(e))}
        except Exception as e:
            return {"error": str(e)}

    def _handle_stream_response(self, response) -> Generator:
        for line in response.iter_lines():
            if line:
                if line.strip() == b"data: [DONE]":
                    break
                if line.startswith(b"data: "):
                    yield json.loads(line[6:].decode("utf-8"))

    def generate_text(
        self,
        prompt: str,
        model: str = "glm-4",
        stream: bool = False,
        temperature: float = None,
        top_p: float = None,
        max_tokens: int = None,
        stop: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
        }
        if temperature is not None:
            data["temperature"] = temperature
        if top_p is not None:
            data["top_p"] = top_p
        if max_tokens is not None:
            data["max_tokens"] = max_tokens
        if stop is not None:
            data["stop"] = [stop]
        return self._post(data, stream=stream)

    def generate_text_with_image(
        self,
        prompt: str,
        image,
        model: str = "glm-4v",
        temperature: float = 0.6,
        top_p: float = None,
        max_tokens: int = None,
        stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        image_base64 = self.image_to_base64(image)
        if not image_base64:
            return {"error": "图片处理失败"}
        data: Dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_base64}},
                    ],
                }
            ],
            "stream": stream,
        }
        if temperature is not None:
            data["temperature"] = temperature
        if top_p is not None:
            data["top_p"] = top_p
        if max_tokens is not None:
            data["max_tokens"] = max_tokens
        return self._post(data, stream=stream)
