"""插件系统（原 util/llm_plugin.py）"""
import base64
import os
import re
from pathlib import Path

from utils.log import logger


class Plugin:
    """LLM 插件基类"""

    def process_input(self, prompt: str) -> str:
        logger.debug(f"Request: {prompt}")
        return prompt

    def process_output(self, response: str) -> str:
        logger.debug(f"Response: {response}")
        return response


class ReplaceImagePlugin(Plugin):
    """将响应中本地图片路径替换为 base64 内联格式"""

    def __init__(self):
        self.pattern = r"(?:^|\s)([^\s()<>\[\]]+\.(?:png|jpg|jpeg|gif|bmp|webp))(?!\))"

    def _convert_to_base64(self, image_path: str) -> str:
        try:
            with open(image_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode()
            ext = Path(image_path).suffix.lstrip(".")
            return f"data:image/{ext};base64,{encoded}"
        except Exception:
            return None

    def _replace_image(self, match):
        path = match.group(1)
        if path.startswith(("http://", "https://", "data:")):
            return path
        abs_path = os.path.abspath(os.path.expanduser(path))
        if os.path.isfile(abs_path):
            b64 = self._convert_to_base64(abs_path)
            if b64:
                return f"![image]({b64})"
        return path

    def process_output(self, response: str) -> str:
        logger.debug(f"Response: {response}")
        return re.sub(self.pattern, self._replace_image, response)
