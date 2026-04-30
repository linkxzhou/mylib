"""HuggingFace 文本生成 API（原 myhuggingface/huggingface_text.py）"""
import os
from typing import Any, Dict, List, Optional

from providers.huggingface.huggingface_base import HuggingFaceBase
from utils.log import logger


class HuggingFaceTextAPI(HuggingFaceBase):
    def __init__(
        self,
        model_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        use_auth_token: Optional[str] = None,
    ) -> None:
        if not model_path:
            model_path = os.getenv("HUGGINGFACE_MODEL_PATH", "Qwen/Qwen2.5-0.5B-Instruct")
        self.model_path = model_path
        super().__init__(model_path, cache_dir, device, use_auth_token)

        self._pipeline = None
        self._tokenizer = None
        self._chat = self.Chat(self)

    def _load_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline, AutoTokenizer
            logger.info(f"加载 HuggingFace 模型: {self.model_path}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                cache_dir=self.cache_dir,
                use_auth_token=self.use_auth_token,
                trust_remote_code=True,
            )
            self._pipeline = pipeline(
                "text-generation",
                model=self.model_path,
                tokenizer=self._tokenizer,
                device=self.device,
                cache_dir=self.cache_dir,
                use_auth_token=self.use_auth_token,
                trust_remote_code=True,
            )
            logger.info(f"HuggingFace 模型加载完成: {self.model_path}")

    def get_model_list(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return [
            {"name": "huggingface/Qwen/Qwen2.5-0.5B-Instruct", "description": "Qwen2.5 0.5B"},
            {"name": "huggingface/Qwen/Qwen2.5-1.5B-Instruct", "description": "Qwen2.5 1.5B"},
            {"name": "huggingface/Qwen/Qwen2.5-7B-Instruct",   "description": "Qwen2.5 7B"},
        ]

    @property
    def chat(self):
        return self._chat

    class Chat:
        def __init__(self, client: "HuggingFaceTextAPI"):
            self.client = client

        def create(
            self,
            messages: List[Dict[str, str]],
            model: str = None,
            temperature: Optional[float] = None,
            top_p: Optional[float] = None,
            max_tokens: Optional[int] = 2048,
            stop: Optional[str] = None,
            **kwargs,
        ) -> Dict[str, Any]:
            try:
                self.client._load_pipeline()
                pipe = self.client._pipeline
                tokenizer = self.client._tokenizer

                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": max_tokens or 2048,
                    "return_full_text": False,
                }
                if temperature is not None:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["do_sample"] = True
                if top_p is not None:
                    gen_kwargs["top_p"] = top_p
                    gen_kwargs["do_sample"] = True

                outputs = pipe(text, **gen_kwargs)
                content = outputs[0]["generated_text"] if outputs else ""
                logger.info(f"HuggingFace 响应: {content[:100]}...")
                return {"choices": [{"message": {"content": content}}]}
            except Exception as e:
                logger.error(f"HuggingFace 调用失败: {e}")
                return {"error": str(e)}
