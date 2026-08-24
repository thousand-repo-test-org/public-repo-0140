"""Tests for the cache_manager module.

Covers Cache, CacheEntry, CacheStats, CacheKeyBuilder,
eviction policies, TTL expiration, batch operations, and edge cases.
"""

import time
import math
import threading
import pytest
from unittest.mock import patch
from cache_manager import (
    Cache,
    CacheEntry,
    CacheStats,
    CacheKeyBuilder,
    CacheFullError,
    EvictionPolicy,
)


class TestCacheEntry:
    """CacheEntry metadata and expiration."""

    def test_not_expired_without_ttl(self):
        entry = CacheEntry(value="x", created_at=time.monotonic(), last_accessed=time.monotonic())
        assert not entry.is_expired

    def test_not_expired_within_ttl(self):
        entry = CacheEntry(
            value="x",
            created_at=time.monotonic(),
            last_accessed=time.monotonic(),
            ttl_seconds=3600,
        )
        assert not entry.is_expired

    def test_expired_past_ttl(self):
        entry = CacheEntry(
            value="x",
            created_at=time.monotonic() - 100,
            last_accessed=time.monotonic(),
            ttl_seconds=1,
        )
        assert entry.is_expired

    def test_touch_updates_metadata(self):
        entry = CacheEntry(value="x", created_at=0, last_accessed=0, access_count=0)
        before = entry.last_accessed
        entry.touch()
        assert entry.access_count == 1
        assert entry.last_accessed >= before


class TestCacheStats:
    """CacheStats aggregation and hit rate."""

    def test_initial_stats(self):
        s = CacheStats()
        assert s.hits == 0
        assert s.misses == 0
        assert s.hit_rate == 0.0
        assert s.total_requests == 0

    def test_hit_rate_calculation(self):
        s = CacheStats(hits=75, misses=25)
        assert math.isclose(s.hit_rate, 0.75)

    def test_hit_rate_all_misses(self):
        s = CacheStats(hits=0, misses=100)
        assert s.hit_rate == 0.0

    def test_reset(self):
        s = CacheStats(hits=10, misses=5, evictions=3)
        s.reset()
        assert s.hits == 0
        assert s.misses == 0
        assert s.evictions == 0


class TestCacheBasicOperations:
    """Core get/put/delete/contains operations."""

    def test_put_and_get(self):
        c = Cache[str, int]()
        c.put("a", 1)
        assert c.get("a") == 1

    def test_get_missing_returns_default(self):
        c = Cache[str, int]()
        assert c.get("missing") is None
        assert c.get("missing", default=42) == 42

    def test_put_overwrites_existing(self):
        c = Cache[str, int]()
        c.put("a", 1)
        c.put("a", 2)
        assert c.get("a") == 2
        assert c.size == 1

    def test_delete_existing(self):
        c = Cache[str, int]()
        c.put("a", 1)
        assert c.delete("a") is True
        assert c.get("a") is None

    def test_delete_missing(self):
        c = Cache[str, int]()
        assert c.delete("missing") is False

    def test_contains_existing(self):
        c = Cache[str, int]()
        c.put("a", 1)
        assert c.contains("a") is True

    def test_contains_missing(self):
        c = Cache[str, int]()
        assert c.contains("missing") is False

    def test_clear(self):
        c = Cache[str, int]()
        c.put("a", 1)
        c.put("b", 2)
        c.clear()
        assert c.size == 0
        assert c.get("a") is None

    def test_keys(self):
        c = Cache[str, int]()
        c.put("x", 1)
        c.put("y", 2)
        assert sorted(c.keys()) == ["x", "y"]

    def test_size_tracking(self):
        c = Cache[str, int](max_entries=100)
        assert c.size == 0
        c.put("a", 1)
        assert c.size == 1
        c.put("b", 2)
        assert c.size == 2
        c.delete("a")
        assert c.size == 1


class TestCacheEviction:
    """Eviction policies — LRU, LFU, FIFO."""

    def test_lru_evicts_least_recently_used(self):
        c = Cache[str, int](max_entries=2, eviction_policy=EvictionPolicy.LRU)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")  # touch a, making b the LRU
        c.put("c", 3)  # should evict b
        assert c.get("a") == 1
        assert c.get("b") is None
        assert c.get("c") == 3

    def test_fifo_evicts_first_inserted(self):
        c = Cache[str, int](max_entries=2, eviction_policy=EvictionPolicy.FIFO)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")  # access doesn't matter for FIFO
        c.put("c", 3)  # should evict a (first in)
        assert c.get("a") is None
        assert c.get("b") == 2
        assert c.get("c") == 3

    def test_lfu_evicts_least_frequently_used(self):
        c = Cache[str, int](max_entries=2, eviction_policy=EvictionPolicy.LFU)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")  # a accessed 1 extra time
        c.get("a")  # a accessed 2 extra times total
        c.put("c", 3)  # should evict b (fewer accesses)
        assert c.get("a") == 1
        assert c.get("b") is None

    def test_eviction_stats(self):
        c = Cache[str, int](max_entries=2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("c", 3)  # evicts one
        assert c.stats.evictions == 1


class TestCacheTTL:
    """Time-to-live expiration."""

    def test_default_ttl_applied(self):
        c = Cache[str, int](default_ttl=0.01)
        c.put("a", 1)
        assert c.get("a") == 1
        time.sleep(0.02)
        assert c.get("a") is None

    def test_per_entry_ttl_overrides_default(self):
        c = Cache[str, int](default_ttl=3600)
        c.put("short", 1, ttl=0.01)
        c.put("long", 2)  # uses default 3600s
        time.sleep(0.02)
        assert c.get("short") is None
        assert c.get("long") == 2

    def test_expired_entry_removed_on_contains(self):
        c = Cache[str, int](default_ttl=0.01)
        c.put("a", 1)
        time.sleep(0.02)
        assert not c.contains("a")
        assert c.stats.expirations >= 1

    def test_no_ttl_never_expires(self):
        c = Cache[str, int]()
        c.put("a", 1)
        assert c.get("a") == 1  # no TTL, should never expire


class TestCacheSizeLimit:
    """Size-based eviction (max_size_bytes)."""

    def test_size_bytes_tracking(self):
        c = Cache[str, bytes](max_entries=100, max_size_bytes=1000)
        c.put("a", b"x", size_bytes=100)
        assert c.size_bytes == 100
        c.put("b", b"y", size_bytes=200)
        assert c.size_bytes == 300

    def test_eviction_when_size_exceeded(self):
        c = Cache[str, bytes](max_entries=100, max_size_bytes=200)
        c.put("a", b"x", size_bytes=100)
        c.put("b", b"y", size_bytes=100)
        c.put("c", b"z", size_bytes=150)  # should evict to make room
        assert c.size_bytes <= 200

    def test_size_restored_on_delete(self):
        c = Cache[str, bytes](max_entries=100, max_size_bytes=1000)
        c.put("a", b"x", size_bytes=500)
        c.delete("a")
        assert c.size_bytes == 0


class TestCacheBatchOperations:
    """Batch get and put."""

    def test_get_many(self):
        c = Cache[str, int]()
        c.put("a", 1)
        c.put("b", 2)
        c.put("c", 3)
        result = c.get_many(["a", "c", "missing"])
        assert result == {"a": 1, "c": 3}

    def test_put_many(self):
        c = Cache[str, int]()
        c.put_many({"x": 10, "y": 20, "z": 30})
        assert c.get("x") == 10
        assert c.get("y") == 20
        assert c.get("z") == 30
        assert c.size == 3


class TestCacheGetOrLoad:
    """Compute-on-miss via loader function."""

    def test_loads_on_miss(self):
        c = Cache[str, int]()
        result = c.get_or_load("key", lambda k: 42)
        assert result == 42
        assert c.get("key") == 42

    def test_returns_cached_on_hit(self):
        c = Cache[str, int]()
        c.put("key", 99)
        call_count = 0

        def loader(k):
            nonlocal call_count
            call_count += 1
            return 42

        result = c.get_or_load("key", loader)
        assert result == 99
        assert call_count == 0


class TestCacheHitMissStats:
    """Hit/miss counter accuracy."""

    def test_stats_after_operations(self):
        c = Cache[str, int]()
        c.put("a", 1)
        c.get("a")       # hit
        c.get("a")       # hit
        c.get("missing") # miss
        s = c.stats
        assert s.hits == 2
        assert s.misses == 1
        assert s.total_puts == 1
        assert math.isclose(s.hit_rate, 2 / 3)


class TestCacheValidation:
    """Constructor parameter validation."""

    def test_invalid_max_entries(self):
        with pytest.raises(ValueError, match="max_entries"):
            Cache(max_entries=0)

    def test_invalid_max_size_bytes(self):
        with pytest.raises(ValueError, match="max_size_bytes"):
            Cache(max_size_bytes=-1)

    def test_invalid_default_ttl(self):
        with pytest.raises(ValueError, match="default_ttl"):
            Cache(default_ttl=-1.0)


class TestCacheKeyBuilder:
    """CacheKeyBuilder utility."""

    def test_build_simple(self):
        assert CacheKeyBuilder.build("user", 123) == "user:123"

    def test_build_custom_separator(self):
        assert CacheKeyBuilder.build("a", "b", separator="/") == "a/b"

    def test_hash_key_deterministic(self):
        k1 = CacheKeyBuilder.hash_key("user", 123, "profile")
        k2 = CacheKeyBuilder.hash_key("user", 123, "profile")
        assert k1 == k2
        assert len(k1) == 16

    def test_hash_key_different_inputs(self):
        k1 = CacheKeyBuilder.hash_key("a", "b")
        k2 = CacheKeyBuilder.hash_key("b", "a")
        assert k1 != k2


class TestCacheThreadSafety:
    """Basic concurrency correctness."""

    def test_concurrent_puts(self):
        c = Cache[int, int](max_entries=10000)
        errors = []

        def writer(start: int):
            try:
                for i in range(start, start + 100):
                    c.put(i, i * 2)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(i * 100,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert c.size <= 1000
