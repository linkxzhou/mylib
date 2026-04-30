"""SiliconFlow Embedding（BAAI/bge-* 系列等）"""
import json
from typing import Any, Dict, List, Optional

import requests

from core.base import BaseEmbedding
from providers.siliconflow.siliconflow_base import SiliconFlowBase
from utils.log import logger


class SiliconFlowEmbedding(BaseEmbedding, SiliconFlowBase):
    """SiliconFlow Embedding，支持 BAAI/bge-m3 等托管模型"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model_name: str = "BAAI/bge-m3",
    ) -> None:
        SiliconFlowBase.__init__(self, api_key=api_key, api_base=api_base)
        BaseEmbedding.__init__(self)
        self.model_name = model_name
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        logger.info(f"SiliconFlow Embedding 初始化完成，模型: {model_name}")

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {
                "name": "siliconflow/BAAI/bge-m3",
                "description": "BGE-M3 多语言 (1024d)",
                "dimension": 1024,
            },
            {
                "name": "siliconflow/BAAI/bge-large-zh-v1.5",
                "description": "BGE Large 中文 (1024d)",
                "dimension": 1024,
            },
            {
                "name": "siliconflow/BAAI/bge-large-en-v1.5",
                "description": "BGE Large 英文 (1024d)",
                "dimension": 1024,
            },
        ]

    def _call_embedding_api(self, texts: List[str]) -> List[List[float]]:
        """统一调用 SiliconFlow Embedding API"""
        # SiliconFlow 支持批量，但单次 input 也可以是列表
        payload = {
            "model": self.model_name,
            "input": texts,
            "encoding_format": "float",
        }
        try:
            response = requests.post(
                f"{self.api_base}/embeddings",
                headers=self.headers,
                json=payload,
                timeout=(5, 60),
            )
            response.raise_for_status()
            rj = response.json()
            # 按 index 排序
            items = sorted(rj["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in items]
        except Exception as e:
            logger.error(f"SiliconFlow embedding API 调用失败: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        return self._call_embedding_api([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._call_embedding_api(texts)
