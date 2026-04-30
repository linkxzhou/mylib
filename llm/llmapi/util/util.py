"""向后兼容垫片 — 请使用 utils.text"""
import warnings
warnings.warn(
    "util.util 已废弃，请改用 from utils.text import split_model_name, image_to_base64 等",
    DeprecationWarning,
    stacklevel=2,
)
from utils.text import split_model_name, image_to_base64, str_to_md5, load_pkl, save_pkl  # noqa: F401, E402
