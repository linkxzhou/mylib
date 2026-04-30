"""缓存工具模块（原 util/cache.py）"""
import time
from typing import Any, Dict, Optional
from threading import Lock


class Cache:
    """通用带 TTL 的线程安全缓存"""

    def __init__(self, ttl: int = 3600):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = Lock()
        self._default_ttl = ttl

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        with self._lock:
            self._cache[key] = {
                "value": value,
                "expire_at": time.time() + (ttl if ttl is not None else self._default_ttl),
            }

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key not in self._cache:
                return default
            cache_data = self._cache[key]
            if time.time() > cache_data["expire_at"]:
                del self._cache[key]
                return default
            return cache_data["value"]

    def delete(self, key: str) -> None:
        with self._lock:
            self._cache.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def cleanup(self) -> None:
        """清理所有过期条目"""
        with self._lock:
            now = time.time()
            expired = [k for k, v in self._cache.items() if now > v["expire_at"]]
            for k in expired:
                del self._cache[k]

    def has_key(self, key: str) -> bool:
        with self._lock:
            if key not in self._cache:
                return False
            if time.time() > self._cache[key]["expire_at"]:
                del self._cache[key]
                return False
            return True


# 全局单例缓存
global_cache = Cache()
