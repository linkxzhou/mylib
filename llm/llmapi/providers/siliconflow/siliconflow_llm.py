"""SiliconFlow LangChain LLM（原 siliconflow/siliconflow_llm.py）"""
from typing import Any, Dict, List, Mapping, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from pydantic import ConfigDict, Field

from providers.siliconflow.siliconflow_text import SiliconFlowTextAPI
from utils.text import process_llm_response


class SiliconFlowLLM(LLM):
    client: SiliconFlowTextAPI = Field(default_factory=SiliconFlowTextAPI)
    model_name: str = Field(default="deepseek-ai/DeepSeek-V3")
    temperature: Optional[float] = Field(default=0.7)
    top_p: Optional[float] = Field(default=0.9)
    max_tokens: Optional[int] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "siliconflow"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        response = self.client.chat.create(
            model=self.model_name,
            messages=messages,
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
