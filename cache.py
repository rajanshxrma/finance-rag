import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
import threading


@dataclass
class CacheEntry:
    value: object
    timestamp: float
    hits: int = 0


class QueryCache:
    """lru cache for rag query results with ttl"""

    def __init__(self, max_size=256, ttl_seconds=3600):
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._cache = OrderedDict()
        self._lock = threading.Lock()
        self.total_hits = 0
        self.total_misses = 0

    def _make_key(self, text):
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, query):
        key = self._make_key(query)
        with self._lock:
            if key not in self._cache:
                self.total_misses += 1
                return None

            entry = self._cache[key]

            # check ttl
            if time.time() - entry.timestamp > self.ttl:
                del self._cache[key]
                self.total_misses += 1
                return None

            # move to end (most recently used)
            self._cache.move_to_end(key)
            entry.hits += 1
            self.total_hits += 1
            return entry.value

    def put(self, query, value):
        key = self._make_key(query)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key].value = value
                self._cache[key].timestamp = time.time()
                return

            if len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)  # evict lru

            self._cache[key] = CacheEntry(
                value=value,
                timestamp=time.time(),
            )

    def get_stats(self):
        with self._lock:
            total = self.total_hits + self.total_misses
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "hits": self.total_hits,
                "misses": self.total_misses,
                "hit_rate": self.total_hits / total if total > 0 else 0.0,
            }

    def clear(self):
        with self._lock:
            self._cache.clear()
            self.total_hits = 0
            self.total_misses = 0


class EmbeddingCache:
    """cache for computed embeddings to avoid re-embedding identical text"""

    def __init__(self, max_size=512):
        self.max_size = max_size
        self._cache = OrderedDict()
        self._lock = threading.Lock()
        self.saved_api_calls = 0

    def _make_key(self, text):
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, text):
        key = self._make_key(text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.saved_api_calls += 1
                return self._cache[key]
            return None

    def put(self, text, embedding):
        key = self._make_key(text)
        with self._lock:
            if len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)
            self._cache[key] = embedding

    def get_stats(self):
        with self._lock:
            return {
                "cached_embeddings": len(self._cache),
                "saved_api_calls": self.saved_api_calls,
            }
