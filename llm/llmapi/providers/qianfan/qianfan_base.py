"""百度千帆 API 基类（原 qianfan/qianfan_base.py）"""
import os
from typing import Any, List, Optional


class QianFanBaseAPI:
    def __init__(self):
        self.api_key = os.getenv("QIANFAN_API_KEY")
        if not self.api_key:
            raise ValueError("请设置环境变量 QIANFAN_API_KEY")
        self.base_url = "https://qianfan.baidubce.com/v2/chat/completions"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def get_model_list(self) -> List[Any]:
        return [
            {"name": "qianfan/ernie-4.5-8k-preview",      "description": "ERNIE 4.5 8K"},
            {"name": "qianfan/ernie-4.0-8k-latest",        "description": "ERNIE 4.0 8K"},
            {"name": "qianfan/ernie-4.0-turbo-8k-latest",  "description": "ERNIE 4.0 Turbo 8K"},
            {"name": "qianfan/ernie-4.0-turbo-128k",       "description": "ERNIE 4.0 Turbo 128K"},
            {"name": "qianfan/ernie-speed-8k",             "description": "ERNIE Speed 8K"},
            {"name": "qianfan/ernie-speed-128k",           "description": "ERNIE Speed 128K"},
            {"name": "qianfan/deepseek-v3",                "description": "DeepSeek V3"},
            {"name": "qianfan/deepseek-r1",                "description": "DeepSeek R1"},
            {"name": "qianfan/qwq-32b",                    "description": "QwQ-32B"},
            {"name": "qianfan/deepseek-vl2",               "description": "DeepSeek VL2 多模态"},
            {"name": "qianfan/qwen2.5-vl-7b-instruct",    "description": "Qwen2.5 VL 7B 多模态"},
        ]
