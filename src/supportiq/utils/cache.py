import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import redis


@dataclass
class CacheItem:
    value: Any
    expiry: float


class InMemoryCache:
    """Simple LRU cache with TTL."""

    def __init__(self, maxsize: int = 4096, ttl_seconds: int = 1800):
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, CacheItem] = OrderedDict()

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if not item:
            return None
        if item.expiry < time.time():
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return item.value

    def set(self, key: str, value: Any) -> None:
        self._store[key] = CacheItem(value=value, expiry=time.time() + self.ttl_seconds)
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)


class RedisCache:
    """Redis cache wrapper storing JSON values."""

    def __init__(self, redis_url: str, ttl_seconds: int = 1800):
        self.ttl_seconds = ttl_seconds
        self.client = redis.from_url(redis_url, decode_responses=True)

    def get(self, key: str) -> Any | None:
        raw = self.client.get(key)
        if raw is None:
            return None
        return json.loads(raw)

    def set(self, key: str, value: Any) -> None:
        self.client.setex(key, self.ttl_seconds, json.dumps(value))


def get_cache(redis_url: str | None, ttl_seconds: int) -> InMemoryCache | RedisCache:
    if not redis_url:
        return InMemoryCache(ttl_seconds=ttl_seconds)
    try:
        cache = RedisCache(redis_url=redis_url, ttl_seconds=ttl_seconds)
        cache.client.ping()
        return cache
    except Exception:
        return InMemoryCache(ttl_seconds=ttl_seconds)
