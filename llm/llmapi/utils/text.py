"""文本与通用工具函数（合并 util/util.py + util/llm_utils.py）"""
import ast
import base64
import hashlib
import io
import json
import pickle
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from utils.log import logger


# ---------------------------------------------------------------------------
# 模型名称处理
# ---------------------------------------------------------------------------

def split_model_name(model_name: str) -> Tuple[Optional[str], str]:
    """将模型名称拆分为 (provider, model) 元组

    Examples:
        >>> split_model_name("openai/gpt-4o")
        ("openai", "gpt-4o")
        >>> split_model_name("gpt-4o")
        (None, "gpt-4o")
        >>> split_model_name("huggingface/BAAI/bge-m3")
        ("huggingface", "BAAI/bge-m3")
    """
    if not isinstance(model_name, str):
        raise TypeError("模型名称必须是字符串类型")
    model_name = model_name.strip()
    if not model_name:
        raise ValueError("模型名称不能为空")

    if model_name.lower().startswith("huggingface"):
        return "huggingface", model_name[len("huggingface"):].strip("/")

    parts = [p.strip() for p in model_name.split("/") if p.strip()]
    if not parts:
        raise ValueError("无效的模型名称格式")
    elif len(parts) == 1:
        return None, parts[0]
    elif len(parts) == 2:
        return parts[0], parts[1]
    else:
        return parts[0], "/".join(parts[1:])


# ---------------------------------------------------------------------------
# 图片工具
# ---------------------------------------------------------------------------

def image_to_base64(image) -> Optional[str]:
    """将图片（文件路径或 PIL Image）转换为 base64 字符串"""
    if image is None:
        return None
    if isinstance(image, str):
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    # PIL Image
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# 哈希 / 序列化工具
# ---------------------------------------------------------------------------

def str_to_md5(src: str) -> str:
    m = hashlib.md5()
    m.update(src.encode("utf-8"))
    return m.hexdigest()


def load_pkl(persistent_path: str) -> Any:
    """从 pickle 文件加载对象，文件不存在时返回 None"""
    pickle_path = Path(persistent_path).with_suffix(".pkl")
    if pickle_path.exists():
        try:
            with open(pickle_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def save_pkl(python_object: Any, persistent_path: str) -> None:
    """将对象保存为 pickle 文件"""
    pickle_path = Path(persistent_path).with_suffix(".pkl")
    with open(pickle_path, "wb") as f:
        pickle.dump(python_object, f)


# ---------------------------------------------------------------------------
# LLM 响应处理
# ---------------------------------------------------------------------------

def process_llm_response(response: Any) -> str:
    """从统一格式的 LLM 响应字典中提取文本内容，支持 tool_calls"""
    if "error" in response:
        raise ValueError(f"API调用错误: {response['error']}")
    if "choices" not in response:
        raise ValueError("API响应格式错误")

    message = response["choices"][0]["message"]
    content = message.get("content")

    # 优先返回带 tool_calls 的组合结构（新标准）
    if "tool_calls" in message and message["tool_calls"]:
        return json.dumps(
            {"content": content or "", "tool_calls": message["tool_calls"]},
            ensure_ascii=False,
        )

    # 兼容旧版 function_call
    if not content:
        if "tool_calls" in message:
            return json.dumps(message["tool_calls"], ensure_ascii=False)
        if "function_call" in message:
            return json.dumps(message["function_call"], ensure_ascii=False)

    return content if content is not None else ""


def safe_literal_eval(
    response: Union[str, Tuple[bool, str]],
    replace_list: List[str] = None,
) -> Any:
    """安全地将 LLM 响应解析为 Python 对象，失败时返回空列表"""
    if isinstance(response, tuple) and len(response) == 2:
        success, text = response
        if not success:
            logger.warning(f"LLM响应失败: {text}")
            return []
    else:
        text = response

    if replace_list:
        for s in replace_list:
            text = str(text).replace(s, "")

    text_str = str(text).strip()
    try:
        return ast.literal_eval(text_str)
    except (ValueError, SyntaxError):
        try:
            start = text_str.find("[")
            end = text_str.rfind("]")
            if start != -1 and end != -1:
                return ast.literal_eval(text_str[start : end + 1])
        except Exception as e:
            logger.warning(f"解析文本为Python对象失败: {str(e)}")
    return []
