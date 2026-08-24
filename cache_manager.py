"""Thread-safe in-memory cache with TTL, LRU eviction, and size limits.

Provides a generic caching layer with configurable eviction policies,
time-based expiration, hit/miss statistics, and batch operations.
"""

from __future__ import annotations

import time
import threading
import hashlib
from typing import TypeVar, Generic, Callable, Optional, Any
from dataclasses import dataclass, field
from collections import OrderedDict
from enum import Enum, auto

K = TypeVar("K")
V = TypeVar("V")


class EvictionPolicy(Enum):
    """Cache eviction strategy when capacity is reached."""
    LRU = auto()    # Least Recently Used
    LFU = auto()    # Least Frequently Used
    FIFO = auto()   # First In First Out


@dataclass
class CacheEntry(Generic[V]):
    """Internal cache entry with metadata for eviction decisions."""
    value: V
    created_at: float
    last_accessed: float
    access_count: int = 0
    ttl_seconds: float = 0.0
    size_bytes: int = 0

    @property
    def is_expired(self) -> bool:
        """Check if the entry has exceeded its TTL."""
        if self.ttl_seconds <= 0:
            return False
        return (time.monotonic() - self.created_at) > self.ttl_seconds

    def touch(self) -> None:
        """Update access metadata."""
        self.last_accessed = time.monotonic()
        self.access_count += 1


@dataclass
class CacheStats:
    """Aggregate cache performance statistics."""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    total_puts: int = 0
    total_deletes: int = 0

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as a fraction in [0, 1]."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    @property
    def total_requests(self) -> int:
        return self.hits + self.misses

    def reset(self) -> None:
        """Reset all counters to zero."""
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0
        self.total_puts = 0
        self.total_deletes = 0


class CacheFullError(Exception):
    """Raised when the cache cannot accommodate a new entry."""
    pass


class Cache(Generic[K, V]):
    """Thread-safe in-memory cache with TTL and configurable eviction.

    Features:
    - Configurable maximum entry count and total size in bytes
    - Per-entry TTL with lazy expiration on access
    - LRU, LFU, or FIFO eviction policies
    - Hit/miss/eviction statistics
    - Batch get/put operations
    - Optional compute-on-miss via loader function

    Thread safety: all public methods are protected by a reentrant lock.
    """

    def __init__(
        self,
        max_entries: int = 1000,
        max_size_bytes: int = 0,
        default_ttl: float = 0.0,
        eviction_policy: EvictionPolicy = EvictionPolicy.LRU,
    ) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        if max_size_bytes < 0:
            raise ValueError(f"max_size_bytes must be non-negative, got {max_size_bytes}")
        if default_ttl < 0:
            raise ValueError(f"default_ttl must be non-negative, got {default_ttl}")

        self._max_entries = max_entries
        self._max_size_bytes = max_size_bytes
        self._default_ttl = default_ttl
        self._policy = eviction_policy
        self._store: OrderedDict[K, CacheEntry[V]] = OrderedDict()
        self._current_size_bytes = 0
        self._stats = CacheStats()
        self._lock = threading.RLock()

    def get(self, key: K, default: V | None = None) -> V | None:
        """Retrieve a value by key, returning default if not found or expired."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._stats.misses += 1
                return default

            if entry.is_expired:
                self._remove_entry(key)
                self._stats.expirations += 1
                self._stats.misses += 1
                return default

            entry.touch()
            if self._policy == EvictionPolicy.LRU:
                self._store.move_to_end(key)
            self._stats.hits += 1
            return entry.value

    def get_or_load(self, key: K, loader: Callable[[K], V], ttl: float | None = None) -> V:
        """Get a value, computing it via loader on cache miss.

        The loader is called outside the lock to avoid holding the lock
        during potentially expensive computation. This means the loader
        may be called multiple times for the same key under contention —
        last writer wins.
        """
        value = self.get(key)
        if value is not None:
            return value

        computed = loader(key)
        self.put(key, computed, ttl=ttl)
        return computed

    def put(self, key: K, value: V, ttl: float | None = None, size_bytes: int = 0) -> None:
        """Store a key-value pair in the cache.

        If the key already exists, its value and metadata are replaced.
        If the cache is full, entries are evicted according to the
        configured eviction policy.
        """
        effective_ttl = ttl if ttl is not None else self._default_ttl
        now = time.monotonic()

        with self._lock:
            # Remove existing entry if present (to update size tracking)
            if key in self._store:
                self._remove_entry(key)

            # Evict expired entries first
            self._evict_expired()

            # Evict by policy until we have room
            while len(self._store) >= self._max_entries:
                self._evict_one()

            if self._max_size_bytes > 0:
                while self._current_size_bytes + size_bytes > self._max_size_bytes and self._store:
                    self._evict_one()

            entry = CacheEntry(
                value=value,
                created_at=now,
                last_accessed=now,
                ttl_seconds=effective_ttl,
                size_bytes=size_bytes,
            )
            self._store[key] = entry
            self._current_size_bytes += size_bytes
            self._stats.total_puts += 1

    def delete(self, key: K) -> bool:
        """Remove a key from the cache. Returns True if the key existed."""
        with self._lock:
            if key not in self._store:
                return False
            self._remove_entry(key)
            self._stats.total_deletes += 1
            return True

    def contains(self, key: K) -> bool:
        """Check if a key exists and is not expired (without updating access metadata)."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return False
            if entry.is_expired:
                self._remove_entry(key)
                self._stats.expirations += 1
                return False
            return True

    def get_many(self, keys: list[K]) -> dict[K, V]:
        """Batch get — returns a dict of found (non-expired) entries."""
        result = {}
        for key in keys:
            value = self.get(key)
            if value is not None:
                result[key] = value
        return result

    def put_many(self, items: dict[K, V], ttl: float | None = None) -> None:
        """Batch put — stores multiple key-value pairs."""
        for key, value in items.items():
            self.put(key, value, ttl=ttl)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._store.clear()
            self._current_size_bytes = 0

    @property
    def stats(self) -> CacheStats:
        """Return a snapshot of cache statistics."""
        with self._lock:
            return CacheStats(
                hits=self._stats.hits,
                misses=self._stats.misses,
                evictions=self._stats.evictions,
                expirations=self._stats.expirations,
                total_puts=self._stats.total_puts,
                total_deletes=self._stats.total_deletes,
            )

    @property
    def size(self) -> int:
        """Current number of entries in the cache."""
        with self._lock:
            return len(self._store)

    @property
    def size_bytes(self) -> int:
        """Current total size of cached entries in bytes."""
        with self._lock:
            return self._current_size_bytes

    def keys(self) -> list[K]:
        """Return a snapshot of all non-expired keys."""
        with self._lock:
            return [k for k, e in self._store.items() if not e.is_expired]

    def _remove_entry(self, key: K) -> None:
        """Remove an entry and update size tracking (caller must hold lock)."""
        entry = self._store.pop(key, None)
        if entry is not None:
            self._current_size_bytes -= entry.size_bytes

    def _evict_expired(self) -> None:
        """Remove all expired entries (caller must hold lock)."""
        expired_keys = [k for k, e in self._store.items() if e.is_expired]
        for key in expired_keys:
            self._remove_entry(key)
            self._stats.expirations += 1

    def _evict_one(self) -> None:
        """Evict a single entry according to the eviction policy (caller must hold lock)."""
        if not self._store:
            return

        if self._policy == EvictionPolicy.LRU:
            # OrderedDict: first item is least recently used
            victim_key = next(iter(self._store))
        elif self._policy == EvictionPolicy.LFU:
            # Find entry with lowest access count
            victim_key = min(self._store, key=lambda k: self._store[k].access_count)
        elif self._policy == EvictionPolicy.FIFO:
            # First inserted
            victim_key = next(iter(self._store))
        else:
            victim_key = next(iter(self._store))

        self._remove_entry(victim_key)
        self._stats.evictions += 1


class CacheKeyBuilder:
    """Utility for building composite cache keys from multiple components.

    Produces deterministic, collision-resistant string keys by hashing
    the concatenated components.
    """

    @staticmethod
    def build(*parts: Any, separator: str = ":") -> str:
        """Build a cache key from multiple parts."""
        return separator.join(str(p) for p in parts)

    @staticmethod
    def hash_key(*parts: Any) -> str:
        """Build a hashed cache key for long or complex inputs."""
        raw = "|".join(str(p) for p in parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
