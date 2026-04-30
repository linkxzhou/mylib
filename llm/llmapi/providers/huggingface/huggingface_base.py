"""HuggingFace 基类（原 myhuggingface/huggingface_base.py）"""
import os
from typing import Any, Dict, Optional

from utils.log import logger


class HuggingFaceBase:
    def __init__(
        self,
        model_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        use_auth_token: Optional[str] = None,
    ) -> None:
        if not model_path:
            raise ValueError("未设置 HuggingFace 模型路径")
        self.model_path = model_path
        self.cache_dir = cache_dir or os.getenv("HUGGINGFACE_CACHE_DIR")
        self.device = device
        self.use_auth_token = use_auth_token or os.getenv("HUGGINGFACE_TOKEN")
        logger.info(f"HuggingFace 已初始化，模型: {self.model_path}")

    def validate_model_path(self) -> bool:
        try:
            from transformers import AutoConfig
            return AutoConfig.from_pretrained(self.model_path, cache_dir=self.cache_dir) is not None
        except Exception as e:
            logger.error(f"模型路径验证失败: {e}")
            return False

    def get_model_info(self) -> Dict[str, Any]:
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(self.model_path, cache_dir=self.cache_dir)
            return {
                "model_type": cfg.model_type,
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
            }
        except Exception as e:
            return {"error": str(e)}

    @property
    def default_model(self) -> str:
        return "Qwen/Qwen2.5-0.5B-Instruct"
