"""向后兼容垫片 — 请使用 utils.log"""
import warnings
warnings.warn(
    "util.mylog 已废弃，请改用 from utils.log import logger",
    DeprecationWarning,
    stacklevel=2,
)
from utils.log import logger, setup_logging  # noqa: F401, E402
