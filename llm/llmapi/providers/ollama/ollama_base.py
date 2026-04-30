"""Ollama API 基类（原 myollama/ollama_base.py）"""
import os
from typing import Optional

import requests

from utils.log import logger


class OllamaBase:
    def __init__(self, api_base: Optional[str] = None) -> None:
        self.api_base = api_base or os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
        logger.info(f"Ollama API 已初始化，base: {self.api_base}")

    def validate_connection(self) -> bool:
        try:
            resp = requests.get(f"{self.api_base}/api/version", timeout=5)
            if resp.status_code == 200:
                logger.info(f"Ollama 连接成功: {resp.json().get('version', '未知')}")
                return True
            return False
        except Exception as e:
            logger.error(f"Ollama 连接失败: {e}")
            return False

    @property
    def default_model(self) -> str:
        return "llama3.2:1b"
