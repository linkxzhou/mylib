"""智谱 AI LangChain LLM（原 zhipu/zhipu_llm.py）"""
from typing import Any, Dict, List, Mapping, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from pydantic import ConfigDict, Field

from providers.zhipu.zhipu_text import ZhipuTextAPI
from utils.log import logger
from utils.text import process_llm_response


class ZhipuLLM(LLM):
    client: ZhipuTextAPI = Field(default_factory=ZhipuTextAPI)
    model_name: str = Field(default="glm-4")
    temperature: Optional[float] = Field(default=0.6)
    top_p: Optional[float] = Field(default=0.9)
    max_tokens: Optional[int] = Field(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "zhipu"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        image = kwargs.pop("image", None)
        kwargs.pop("tools", None)

        if image is not None:
            response = self.client.generate_text_with_image(
                prompt=prompt,
                image=image,
                model="glm-4v",
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                **kwargs,
            )
        else:
            response = self.client.generate_text(
                prompt=prompt,
                model=self.model_name,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                stop=stop[0] if stop else None,
                **kwargs,
            )
        result = process_llm_response(response)
        logger.info(f"智谱响应: {result[:100]}")
        return result

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
