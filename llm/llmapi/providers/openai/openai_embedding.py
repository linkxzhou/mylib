"""OpenAI Embedding（text-embedding-ada-002 / text-embedding-3-*）"""
from typing import Any, Dict, List, Optional

from openai import OpenAI

from core.base import BaseEmbedding
from providers.openai.openai_base import OpenAIBase
from utils.log import logger


class OpenAIEmbedding(BaseEmbedding, OpenAIBase):
    """OpenAI Embedding，支持 text-embedding-3-small / text-embedding-3-large 等"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model_name: str = "text-embedding-3-small",
    ) -> None:
        OpenAIBase.__init__(self, api_key=api_key, api_base=api_base)
        BaseEmbedding.__init__(self)
        self.model_name = model_name
        self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        logger.info(f"OpenAI Embedding 初始化完成，模型: {model_name}")

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {
                "name": "openai/text-embedding-ada-002",
                "description": "OpenAI Ada-002 (1536d)",
                "dimension": 1536,
            },
            {
                "name": "openai/text-embedding-3-small",
                "description": "OpenAI Embedding v3 Small (1536d)",
                "dimension": 1536,
            },
            {
                "name": "openai/text-embedding-3-large",
                "description": "OpenAI Embedding v3 Large (3072d)",
                "dimension": 3072,
            },
        ]

    def embed_query(self, text: str) -> List[float]:
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI embed_query 失败: {e}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
            )
            # 按 index 排序确保顺序一致
            return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
        except Exception as e:
            logger.error(f"OpenAI embed_documents 失败: {e}")
            raise
