"""Ollama API 封装（原 myollama/ollama_text.py）"""
from typing import Any, Dict, List, Optional, Union

import requests

from providers.ollama.ollama_base import OllamaBase
from utils.log import logger


class OllamaTextAPI(OllamaBase):
    def __init__(self, api_base: Optional[str] = None) -> None:
        super().__init__(api_base)
        self._chat = self.Chat(self)

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        try:
            resp = requests.get(f"{self.api_base}/api/tags", timeout=5)
            if resp.status_code == 200:
                return [
                    {
                        "name": f"ollama/{m['name']}",
                        "description": f"Ollama 本地模型: {m['name']}",
                    }
                    for m in resp.json().get("models", [])
                    if m.get("name")
                ]
        except Exception as e:
            logger.error(f"获取 Ollama 模型列表失败: {e}")
        return []

    @property
    def chat(self):
        return self._chat

    class Chat:
        def __init__(self, client: "OllamaTextAPI"):
            self.client = client

        def _strip_prefix(self, model: str) -> str:
            return model[len("ollama/"):] if model.startswith("ollama/") else model

        def create(
            self,
            messages: List[Dict[str, str]],
            model: str = "llama3.2:1b",
            temperature: Optional[float] = None,
            top_p: Optional[float] = None,
            max_tokens: Optional[int] = None,
            stop: Optional[Union[str, List[str]]] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            try:
                params: Dict[str, Any] = {
                    "model": self._strip_prefix(model),
                    "messages": messages,
                    "stream": False,
                }
                if temperature is not None:
                    params["temperature"] = temperature
                if top_p is not None:
                    params["top_p"] = top_p
                if max_tokens is not None:
                    params["max_tokens"] = max_tokens
                if stop is not None:
                    params["stop"] = [stop] if isinstance(stop, str) else stop

                resp = requests.post(f"{self.client.api_base}/api/chat", json=params)
                if resp.status_code == 200:
                    content = resp.json().get("message", {}).get("content", "")
                    logger.info(f"Ollama 响应: {content[:100]}...")
                    return {"choices": [{"message": {"content": content}}]}
                error_msg = f"Ollama 调用失败，状态: {resp.status_code}"
                logger.error(error_msg)
                return {"error": error_msg}
            except Exception as e:
                logger.error(f"Ollama 调用异常: {e}")
                return {"error": str(e)}

        def generate(
            self,
            prompt: str,
            model: str = "llama3.2:1b",
            temperature: Optional[float] = None,
            top_p: Optional[float] = None,
            max_tokens: Optional[int] = None,
            stop: Optional[Union[str, List[str]]] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            try:
                params: Dict[str, Any] = {
                    "model": self._strip_prefix(model),
                    "prompt": prompt,
                    "stream": False,
                }
                if temperature is not None:
                    params["temperature"] = temperature
                if top_p is not None:
                    params["top_p"] = top_p
                if max_tokens is not None:
                    params["max_tokens"] = max_tokens
                if stop is not None:
                    params["stop"] = [stop] if isinstance(stop, str) else stop

                resp = requests.post(f"{self.client.api_base}/api/generate", json=params)
                if resp.status_code == 200:
                    content = resp.json().get("response", "")
                    logger.info(f"Ollama generate 响应: {content[:100]}...")
                    return {"choices": [{"message": {"content": content}}]}
                error_msg = f"Ollama generate 失败，状态: {resp.status_code}"
                logger.error(error_msg)
                return {"error": error_msg}
            except Exception as e:
                logger.error(f"Ollama generate 异常: {e}")
                return {"error": str(e)}
