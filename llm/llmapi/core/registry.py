"""模型注册表（原 get_model_list.py）

SUPPORTED_MODELS 是 provider_name -> LLM 类 的映射，
get_text_model_list() 遍历所有 provider 获取可用模型列表。
"""
from typing import Any, Dict, List

from utils.log import logger

# 延迟导入，避免在 import 阶段触发 API key 校验
def _build_supported_models() -> Dict[str, Any]:
    from providers.qianfan.qianfan_llm import QianFanLLM
    from providers.qwen.qwen_llm import QwenLLM
    from providers.zhipu.zhipu_llm import ZhipuLLM
    from providers.openai.openai_llm import OpenAILLM
    from providers.ollama.ollama_llm import OllamaLLM
    from providers.siliconflow.siliconflow_llm import SiliconFlowLLM
    from providers.huggingface.huggingface_llm import HuggingFaceLLM

    return {
        "qianfan": QianFanLLM,
        "qwen": QwenLLM,
        "zhipu": ZhipuLLM,
        "openai": OpenAILLM,
        "ollama": OllamaLLM,
        "siliconflow": SiliconFlowLLM,
        "huggingface": HuggingFaceLLM,
    }


# 顶层访问入口（首次调用时构建）
_SUPPORTED_MODELS: Dict[str, Any] = {}


def get_supported_models() -> Dict[str, Any]:
    global _SUPPORTED_MODELS
    if not _SUPPORTED_MODELS:
        _SUPPORTED_MODELS = _build_supported_models()
    return _SUPPORTED_MODELS


# 向后兼容别名：作为属性代理，避免模块级别就触发 Provider import
class _LazyDict(dict):
    """首次访问时才真正构建的懒加载字典"""
    _loaded = False

    def _ensure_loaded(self):
        if not self._loaded:
            self.update(get_supported_models())
            self._loaded = True

    def __getitem__(self, key):
        self._ensure_loaded()
        return super().__getitem__(key)

    def __contains__(self, key):
        self._ensure_loaded()
        return super().__contains__(key)

    def get(self, key, default=None):
        self._ensure_loaded()
        return super().get(key, default)

    def keys(self):
        self._ensure_loaded()
        return super().keys()

    def items(self):
        self._ensure_loaded()
        return super().items()

    def values(self):
        self._ensure_loaded()
        return super().values()


SUPPORTED_MODELS = _LazyDict()


def get_text_model_list() -> List[Dict[str, Any]]:
    """遍历所有 Provider，汇总可用文本模型列表"""
    model_list: List[Dict[str, Any]] = []
    for provider_name, llm_class in get_supported_models().items():
        try:
            instance = llm_class()
            models = instance.client.get_model_list()
            if models:
                model_list.extend(models)
                logger.info(f"加载 {provider_name} 模型列表: {len(models)} 个")
            else:
                logger.warning(f"{provider_name} 模型列表为空")
        except Exception as e:
            logger.error(f"加载 {provider_name} 模型列表失败: {e}")
    return model_list


def get_multi_model_list() -> List[Dict[str, Any]]:
    """获取多模态模型列表（预留扩展）"""
    return []
