"""向后兼容垫片 — 请使用 core.base"""
import warnings
warnings.warn(
    "util.base 已废弃，请改用 from core.base import BaseEmbedding, Chunk",
    DeprecationWarning,
    stacklevel=2,
)
from core.base import BaseEmbedding, Chunk  # noqa: F401, E402
