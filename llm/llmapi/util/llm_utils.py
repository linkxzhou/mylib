"""向后兼容垫片 — 请使用 utils.text"""
import warnings
warnings.warn(
    "util.llm_utils 已废弃，请改用 from utils.text import process_llm_response, safe_literal_eval",
    DeprecationWarning,
    stacklevel=2,
)
from utils.text import process_llm_response, safe_literal_eval  # noqa: F401, E402
