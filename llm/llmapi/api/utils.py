"""API 辅助函数"""
from typing import Dict, List, Optional, Tuple


def resolve_provider(model: str, provider: Optional[str] = None) -> Tuple[str, str]:
    """从 model 名称和可选 provider 解析出 (provider, model_name)"""
    if provider:
        return provider, model
    if "/" in model:
        parts = model.split("/", 1)
        return parts[0], parts[1]
    return "openai", model


def build_messages(raw_messages) -> List[Dict]:
    """将请求消息列表转换为简单字典格式"""
    result = []
    for msg in raw_messages:
        content = msg.content
        if isinstance(content, list):
            content = " ".join(
                p.text for p in content if getattr(p, "type", None) == "text" and p.text
            )
        result.append({"role": msg.role, "content": content or ""})
    return result
