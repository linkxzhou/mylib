"""通义千问 API 基类（原 qwen/qwen_base.py）"""
import os
from typing import Optional

from utils.log import logger


class QwenBase:
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("未设置通义千问 API 密钥（DASHSCOPE_API_KEY）")
        self.api_base = api_base or os.getenv("DASHSCOPE_API_BASE")
        logger.info("通义千问 API 配置已初始化")

    @property
    def default_model(self) -> str:
        return "qwen-turbo"
