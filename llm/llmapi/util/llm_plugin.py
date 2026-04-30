"""向后兼容垫片 — 请使用 core.plugin"""
import warnings
warnings.warn(
    "util.llm_plugin 已废弃，请改用 from core.plugin import Plugin, ReplaceImagePlugin",
    DeprecationWarning,
    stacklevel=2,
)
from core.plugin import Plugin, ReplaceImagePlugin  # noqa: F401, E402
