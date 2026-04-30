"""搜索工具模块（原 util/duckduckgo.py）"""
from itertools import islice
from typing import Any, Dict, List

from utils.log import logger


class DuckDuckGoSearch:
    """DuckDuckGo 搜索封装"""

    def __init__(self):
        from duckduckgo_search import DDGS

        self.ddgs = DDGS()

    def search(
        self,
        keywords: str,
        max_results: int = 10,
        safesearch: str = "Off",
        timelimit: str = "y",
    ) -> Dict[str, List[Dict[str, Any]]]:
        try:
            results = list(
                islice(
                    self.ddgs.text(
                        keywords,
                        safesearch=safesearch,
                        timelimit=timelimit,
                        backend="lite",
                    ),
                    max_results,
                )
            )
            return {"results": results}
        except Exception as e:
            logger.error(f"文本搜索出错: {e}")
            return {"results": [], "error": str(e)}

    def search_answers(
        self, keywords: str, max_results: int = 5
    ) -> Dict[str, List[Dict[str, Any]]]:
        try:
            results = list(
                islice(
                    self.ddgs.text(
                        keywords,
                        safesearch="Off",
                        timelimit="y",
                        backend="lite",
                        region="wt-wt",
                    ),
                    max_results,
                )
            )
            return {"results": results}
        except Exception as e:
            logger.error(f"问答搜索出错: {e}")
            return {"results": [], "error": str(e)}

    def search_images(
        self, keywords: str, max_results: int = 10, safesearch: str = "Off"
    ) -> Dict[str, List[Dict[str, Any]]]:
        try:
            results = list(
                islice(
                    self.ddgs.images(keywords, safesearch=safesearch, timelimit=None),
                    max_results,
                )
            )
            return {"results": results}
        except Exception as e:
            logger.error(f"图片搜索出错: {e}")
            return {"results": [], "error": str(e)}

    def search_videos(
        self,
        keywords: str,
        max_results: int = 10,
        safesearch: str = "Off",
        resolution: str = "high",
    ) -> Dict[str, List[Dict[str, Any]]]:
        try:
            results = list(
                islice(
                    self.ddgs.videos(
                        keywords,
                        safesearch=safesearch,
                        timelimit=None,
                        resolution=resolution,
                    ),
                    max_results,
                )
            )
            return {"results": results}
        except Exception as e:
            logger.error(f"视频搜索出错: {e}")
            return {"results": [], "error": str(e)}
