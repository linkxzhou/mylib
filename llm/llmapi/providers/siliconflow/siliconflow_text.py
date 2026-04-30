"""SiliconFlow API 封装（原 siliconflow/siliconflow_text.py）"""
import json
import time
from typing import Any, Dict, List, Optional

import requests

from providers.siliconflow.siliconflow_base import SiliconFlowBase
from utils.log import logger


class SiliconFlowTextAPI(SiliconFlowBase):
    def __init__(self) -> None:
        super().__init__()
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self._chat = self.Chat(self)

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {"name": "siliconflow/deepseek-ai/DeepSeek-V3", "description": "DeepSeek V3"},
            {"name": "siliconflow/Qwen/QwQ-32B",            "description": "Qwen QwQ-32B"},
        ]

    @property
    def chat(self):
        return self._chat

    class Chat:
        def __init__(self, client: "SiliconFlowTextAPI"):
            self.client = client

        def create(
            self,
            messages: List[Dict[str, str]],
            model: str = "deepseek-ai/DeepSeek-V3",
            temperature: Optional[float] = 0.7,
            top_p: Optional[float] = 0.9,
            max_tokens: Optional[int] = None,
            stop: Optional[str] = None,
            stream: bool = False,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            try:
                # 保留最后两段作为模型名（如 deepseek-ai/DeepSeek-V3）
                if "/" in model:
                    model = "/".join(model.split("/")[-2:])

                params: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "stream": stream,
                    **kwargs,
                }
                if temperature is not None:
                    params["temperature"] = temperature
                if top_p is not None:
                    params["top_p"] = top_p
                if max_tokens is not None:
                    params["max_tokens"] = max_tokens
                if stop is not None:
                    params["stop"] = [stop] if isinstance(stop, str) else stop

                logger.debug(f"SiliconFlow 请求: {json.dumps(params, ensure_ascii=False)}")
                response = requests.post(
                    f"{self.client.api_base}/chat/completions",
                    headers=self.client.headers,
                    json=params,
                    stream=stream,
                    timeout=(5, 300),
                )
                response.raise_for_status()

                if stream:
                    return self._handle_streaming_response(response)

                rj = response.json()
                result = {
                    "id": rj.get("id", f"chatcmpl-{int(time.time())}"),
                    "object": "chat.completion",
                    "created": rj.get("created", int(time.time())),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": rj.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content", ""),
                        },
                        "finish_reason": rj.get("choices", [{}])[0].get("finish_reason", "stop"),
                    }],
                    "usage": rj.get("usage", {}),
                }
                content = result["choices"][0]["message"]["content"]
                logger.info(f"SiliconFlow 响应: {content[:100]}...")
                return result

            except Exception as e:
                error_msg = f"SiliconFlow API 调用失败: {e}"
                logger.error(error_msg)
                return {"error": error_msg}

        def _handle_streaming_response(self, response) -> Dict[str, Any]:
            try:
                collected_messages = []
                collected_chunks = []
                for line in response.iter_lines():
                    if line:
                        line = line.decode("utf-8")
                        if line.startswith("data: "):
                            if line == "data: [DONE]":
                                break
                            chunk = json.loads(line[6:])
                            collected_chunks.append(chunk)
                            delta_content = (
                                chunk.get("choices", [{}])[0]
                                .get("delta", {})
                                .get("content", "")
                            )
                            if delta_content:
                                collected_messages.append(delta_content)
                full_message = "".join(collected_messages)
                first = collected_chunks[0] if collected_chunks else {}
                return {
                    "id": first.get("id", f"chatcmpl-{int(time.time())}"),
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": first.get("model", ""),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": full_message},
                        "finish_reason": "stop",
                    }],
                    "usage": {},
                }
            except Exception as e:
                return {"error": f"流式响应处理失败: {e}"}
