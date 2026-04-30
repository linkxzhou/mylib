"""智谱 AI API 基类（原 zhipu/zhipu_base.py）"""
import os
from typing import Dict

from utils.log import logger


class ZhipuBaseAPI:
    def __init__(self):
        self.api_key = os.environ.get("ZHIPU_API_KEY", "")
        if not self.api_key:
            logger.warning("未设置 ZHIPU_API_KEY 环境变量")
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
