"""百度千帆 LangChain LLM（原 qianfan/qianfan_llm.py）"""
from typing import Any, Dict, List, Mapping, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from pydantic import ConfigDict, Field

from providers.qianfan.qianfan_text import QianFanTextAPI
from utils.log import logger
from utils.text import process_llm_response


class QianFanLLM(LLM):
    client: QianFanTextAPI = Field(default_factory=QianFanTextAPI)
    model_name: str = Field(default="deepseek-v3")
    temperature: Optional[float] = Field(default=0.6)
    top_p: Optional[float] = Field(default=0.9)
    max_tokens: Optional[int] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "qianfan"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        messages = kwargs.pop("messages", None)
        image = kwargs.pop("image", None)
        kwargs.pop("tools", None)

        if messages:
            messages.append({"role": "user", "content": prompt})
        else:
            messages = [{"role": "user", "content": prompt}]

        response = self.client.chat.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=stop[0] if stop else None,
            image=image,
            **kwargs,
        )
        result = process_llm_response(response)
        logger.info(f"千帆响应: {result[:100]}")
        return result

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
