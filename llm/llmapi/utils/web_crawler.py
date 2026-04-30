"""网页爬取工具（原 util/web_crawler.py）"""
import asyncio
from typing import List

from langchain_core.documents import Document

from utils.log import logger


class Crawl4AICrawler:
    """基于 crawl4ai 的异步网页爬虫（懒加载）"""

    def __init__(self, **kwargs):
        self.crawler = None
        self.browser_config = kwargs.get("browser_config", None)

    def _lazy_init(self):
        from crawl4ai import AsyncWebCrawler, BrowserConfig  # noqa: F401

        if self.crawler is None:
            config = (
                BrowserConfig.from_kwargs(self.browser_config)
                if self.browser_config
                else None
            )
            self.crawler = AsyncWebCrawler(config=config)

    async def _async_crawl(self, url: str) -> Document:
        if self.crawler is None:
            self._lazy_init()
        async with self.crawler as crawler:
            result = await crawler.arun(url)
            metadata = {
                "reference": url,
                "success": result.success,
                "status_code": result.status_code,
                "media": result.media,
                "links": result.links,
            }
            if hasattr(result, "metadata") and result.metadata:
                metadata["title"] = result.metadata.get("title", "")
                metadata["author"] = result.metadata.get("author", "")
            return Document(page_content=result.markdown or "", metadata=metadata)

    def crawl_url(self, url: str) -> List[Document]:
        try:
            return [asyncio.run(self._async_crawl(url))]
        except Exception as e:
            logger.error(f"爬取 {url} 失败: {e}")
            return []

    async def _async_crawl_many(self, urls: List[str]) -> List[Document]:
        if self.crawler is None:
            self._lazy_init()
        async with self.crawler as crawler:
            results = await crawler.arun_many(urls)
            documents = []
            for result in results:
                metadata = {
                    "reference": result.url,
                    "success": result.success,
                    "status_code": result.status_code,
                    "media": result.media,
                    "links": result.links,
                }
                if hasattr(result, "metadata") and result.metadata:
                    metadata["title"] = result.metadata.get("title", "")
                    metadata["author"] = result.metadata.get("author", "")
                documents.append(
                    Document(page_content=result.markdown or "", metadata=metadata)
                )
            return documents

    def crawl_urls(self, urls: List[str]) -> List[Document]:
        try:
            return asyncio.run(self._async_crawl_many(urls))
        except Exception as e:
            logger.error(f"批量爬取失败: {e}")
            return []
