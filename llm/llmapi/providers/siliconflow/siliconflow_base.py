"""SiliconFlow API 基类（原 siliconflow/siliconflow_base.py）"""
import os
from typing import Optional

from utils.log import logger


class SiliconFlowBase:
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
        if not self.api_key:
            raise ValueError("未设置 SiliconFlow API 密钥（SILICONFLOW_API_KEY）")
        self.api_base = api_base or os.getenv(
            "SILICONFLOW_API_BASE", "https://api.siliconflow.com/v1"
        )
        logger.info("SiliconFlow API 配置已初始化")

    @property
    def default_model(self) -> str:
        return "deepseek-ai/DeepSeek-V3"
