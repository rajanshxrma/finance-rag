import pytest
import time
from cache import QueryCache, EmbeddingCache

def test_query_cache_put_and_get():
    cache = QueryCache(max_size=2)
    cache.put("q1", ["result1"])
    
    assert cache.get("q1") == ["result1"]
    stats = cache.get_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 0

def test_query_cache_miss():
    cache = QueryCache()
    assert cache.get("unknown") is None
    assert cache.get_stats()["misses"] == 1

def test_query_cache_lru_eviction():
    cache = QueryCache(max_size=2)
    cache.put("q1", "r1")
    cache.put("q2", "r2")
    cache.put("q3", "r3") # should evict q1
    
    assert cache.get("q1") is None
    assert cache.get("q2") == "r2"
    assert cache.get("q3") == "r3"

def test_query_cache_ttl():
    # tiny ttl for testing
    cache = QueryCache(ttl_seconds=0.1)
    cache.put("q1", "r1")
    
    # should be there immediately
    assert cache.get("q1") == "r1"
    
    # wait for expiry
    time.sleep(0.2)
    assert cache.get("q1") is None

def test_embedding_cache():
    cache = EmbeddingCache(max_size=2)
    cache.put("t1", [0.1, 0.2])
    
    assert cache.get("t1") == [0.1, 0.2]
    assert cache.get("t2") is None
    assert cache.get_stats()["saved_api_calls"] == 1
