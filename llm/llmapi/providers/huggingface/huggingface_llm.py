"""HuggingFace LangChain LLM（原 myhuggingface/huggingface_llm.py）"""
from typing import Any, Dict, List, Mapping, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from pydantic import ConfigDict, Field

from providers.huggingface.huggingface_text import HuggingFaceTextAPI
from utils.text import process_llm_response


class HuggingFaceLLM(LLM):
    client: HuggingFaceTextAPI = Field(default_factory=HuggingFaceTextAPI)
    model_name: Optional[str] = Field(default=None)
    temperature: Optional[float] = Field(default=None)
    top_p: Optional[float] = Field(default=None)
    max_tokens: Optional[int] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "huggingface"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        if "messages" in kwargs:
            messages = kwargs["messages"] + messages

        response = self.client.chat.create(
            messages=messages,
            model=f"huggingface/{self.model_name}" if self.model_name else None,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=stop[0] if stop else None,
            **kwargs,
        )
        return process_llm_response(response)

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
