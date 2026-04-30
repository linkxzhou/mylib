"""向后兼容垫片 — 请使用 utils.cache"""
import warnings
warnings.warn(
    "util.cache 已废弃，请改用 from utils.cache import Cache, global_cache",
    DeprecationWarning,
    stacklevel=2,
)
from utils.cache import Cache, global_cache  # noqa: F401, E402
