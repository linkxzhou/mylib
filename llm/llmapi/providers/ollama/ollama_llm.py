"""Ollama LangChain LLM（原 myollama/ollama_llm.py）"""
from typing import Any, Dict, List, Mapping, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from pydantic import ConfigDict, Field

from providers.ollama.ollama_text import OllamaTextAPI
from utils.text import process_llm_response


class OllamaLLM(LLM):
    client: OllamaTextAPI = Field(default_factory=OllamaTextAPI)
    model_name: str = Field(default="llama3.2:1b")
    temperature: Optional[float] = Field(default=None)
    top_p: Optional[float] = Field(default=None)
    max_tokens: Optional[int] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "ollama"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        params: Dict[str, Any] = {
            "model": self.model_name,
            "stop": stop,
        }
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        params.update({k: v for k, v in kwargs.items() if k not in params and v is not None})

        if "messages" in kwargs:
            messages = kwargs.pop("messages")
            messages.append({"role": "user", "content": prompt})
            params["messages"] = messages
            response = self.client.chat.create(**params)
        else:
            params["prompt"] = prompt
            response = self.client.chat.generate(**params)
        return process_llm_response(response)

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
