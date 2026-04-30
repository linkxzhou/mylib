"""OpenAI API 基础配置（原 myopenai/openai_base.py）"""
import os
from typing import Optional

from utils.log import logger


class OpenAIBase:
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        organization: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("未设置 OpenAI API 密钥（OPENAI_API_KEY）")
        self.api_base = api_base or os.getenv("OPENAI_API_BASE")
        logger.info("OpenAI API 配置已初始化")

    @property
    def default_model(self) -> str:
        return "gpt-4o"
