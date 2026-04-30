"""HuggingFace Reranker（原 myhuggingface/huggingface_reranker.py）"""
from typing import Any, Dict, List, Optional, Tuple

from core.base import BaseReranker
from providers.huggingface.huggingface_base import HuggingFaceBase
from utils.log import logger


class HuggingFaceRerankerAPI(BaseReranker, HuggingFaceBase):
    def __init__(
        self,
        model_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        use_auth_token: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        if not model_path:
            model_path = "jinaai/jina-reranker-v2-base-multilingual"
        self.model_path = model_path
        HuggingFaceBase.__init__(self, model_path, cache_dir, device, use_auth_token)
        self.max_length = max_length
        self._model = None
        self._tokenizer = None

    def _load_model_and_tokenizer(self):
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info(f"加载 Reranker 模型: {self.model_path}")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            cache_dir=self.cache_dir,
            use_auth_token=self.use_auth_token,
            trust_remote_code=True,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            cache_dir=self.cache_dir,
            use_auth_token=self.use_auth_token,
            device_map=self.device,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        ).to(torch.float32)
        logger.info(f"Reranker 模型加载完成: {self.model_path}")

    @property
    def model(self):
        if self._model is None:
            self._load_model_and_tokenizer()
        return self._model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._load_model_and_tokenizer()
        return self._tokenizer

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {"name": "huggingface/jinaai/jina-reranker-v2-base-multilingual", "description": "Jina Reranker v2"},
        ]

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        with_score: bool = False,
    ) -> List[Any]:
        if not documents:
            return []
        import torch

        try:
            scores = []
            for doc in documents:
                inputs = self.tokenizer(
                    query,
                    doc,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                if self.device != "cpu":
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs)
                if hasattr(outputs, "logits"):
                    if outputs.logits.shape[1] == 2:
                        score = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()[0]
                    else:
                        score = outputs.logits.cpu().numpy()[0][0]
                else:
                    score = outputs[0].cpu().numpy()[0]
                scores.append(score)

            pairs: List[Tuple[str, float]] = sorted(
                zip(documents, scores), key=lambda x: x[1], reverse=True
            )
            if top_k:
                pairs = pairs[:top_k]
            return pairs if with_score else [p[0] for p in pairs]
        except Exception as e:
            logger.error(f"重排失败: {e}")
            return [(doc, 0.0) for doc in documents] if with_score else documents
