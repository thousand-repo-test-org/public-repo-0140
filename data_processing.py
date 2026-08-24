"""Data processing utilities for stream analysis and transformation.

This module provides utilities for processing data streams, including
statistical aggregation, sliding window analysis, anomaly detection,
and configurable pipeline orchestration.
"""

from __future__ import annotations

import math
import hashlib
from typing import TypeVar, Generic, Callable, Iterator
from dataclasses import dataclass, field
from collections import deque

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class StreamStats:
    """Running statistics for a numeric data stream using Welford's algorithm.

    Uses the numerically stable online algorithm described by B.P. Welford (1962)
    to compute mean, variance, and standard deviation in a single pass without
    storing all values.
    """

    count: int = 0
    mean: float = 0.0
    _m2: float = 0.0
    _min: float = float("inf")
    _max: float = float("-inf")

    def update(self, value: float) -> "StreamStats":
        """Incorporate a new value into the running statistics."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self._m2 += delta * delta2
        self._min = min(self._min, value)
        self._max = max(self._max, value)
        return self

    @property
    def variance(self) -> float:
        """Population variance of values seen so far."""
        if self.count < 2:
            return 0.0
        return self._m2 / self.count

    @property
    def std_dev(self) -> float:
        """Population standard deviation."""
        return math.sqrt(self.variance)

    @property
    def range(self) -> float:
        """Range (max - min) of values seen."""
        if self.count == 0:
            return 0.0
        return self._max - self._min


class SlidingWindow(Generic[T]):
    """Fixed-size sliding window over a data stream.

    Maintains the most recent `size` items and provides aggregate operations
    over the window contents. Backed by a collections.deque for O(1)
    append/evict performance.

    Thread-safety is NOT guaranteed — callers must synchronize externally
    if the window is shared across threads.
    """

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError(f"Window size must be positive, got {size}")
        self._size = size
        self._buffer: deque[T] = deque(maxlen=size)

    def push(self, item: T) -> T | None:
        """Add an item to the window.

        Returns the evicted item if the window was full, None otherwise.
        """
        evicted = None
        if len(self._buffer) == self._size:
            evicted = self._buffer[0]
        self._buffer.append(item)
        return evicted

    def items(self) -> list[T]:
        """Return current window contents as a list (oldest first)."""
        return list(self._buffer)

    @property
    def full(self) -> bool:
        """Whether the window has reached its maximum capacity."""
        return len(self._buffer) == self._size

    def __len__(self) -> int:
        return len(self._buffer)

    def __iter__(self) -> Iterator[T]:
        return iter(self._buffer)


@dataclass
class AnomalyResult:
    """Result of an anomaly check on a single data point."""

    value: float
    z_score: float
    is_anomaly: bool
    threshold: float


class AnomalyDetector:
    """Z-score based anomaly detector with configurable sensitivity.

    Uses a sliding window of recent values to compute local statistics,
    then flags points whose z-score exceeds the configured threshold.
    A z-score of 3.0 (default) corresponds to values more than 3 standard
    deviations from the running mean — roughly 0.3% of normally distributed data.
    """

    def __init__(self, window_size: int = 100, threshold: float = 3.0) -> None:
        if threshold <= 0:
            raise ValueError(f"Threshold must be positive, got {threshold}")
        self._window = SlidingWindow[float](window_size)
        self._stats = StreamStats()
        self._threshold = threshold

    def check(self, value: float) -> AnomalyResult:
        """Check whether a value is anomalous relative to the current window.

        Returns an AnomalyResult with the z-score and anomaly flag. During the
        warmup period (fewer than 2 values seen), no anomalies are reported.
        """
        self._window.push(value)
        self._stats.update(value)

        if self._stats.count < 2 or self._stats.std_dev == 0:
            return AnomalyResult(
                value=value, z_score=0.0, is_anomaly=False, threshold=self._threshold
            )

        z = abs(value - self._stats.mean) / self._stats.std_dev
        return AnomalyResult(
            value=value,
            z_score=z,
            is_anomaly=z > self._threshold,
            threshold=self._threshold,
        )

    def reset(self) -> None:
        """Reset the detector, clearing all accumulated statistics."""
        self._window = SlidingWindow[float](self._window._size)
        self._stats = StreamStats()


@dataclass
class PipelineStage(Generic[T, R]):
    """A named transformation stage in a processing pipeline."""

    name: str
    transform: Callable[[T], R]
    skip_none: bool = True


class Pipeline(Generic[T]):
    """Configurable multi-stage data processing pipeline.

    Stages are applied sequentially. If a stage returns None and skip_none
    is True (default), the item is dropped from the pipeline. This enables
    filter-map patterns without explicit filtering stages.

    Example:
        pipeline = Pipeline()
        pipeline.add_stage("validate", lambda x: x if x > 0 else None)
        pipeline.add_stage("transform", lambda x: x * 2)
        result = pipeline.process_batch([1, -2, 3])  # [2, 6]
    """

    def __init__(self) -> None:
        self._stages: list[PipelineStage] = []

    def add_stage(
        self,
        name: str,
        transform: Callable,
        skip_none: bool = True,
    ) -> "Pipeline[T]":
        """Add a named transformation stage to the pipeline."""
        self._stages.append(
            PipelineStage(name=name, transform=transform, skip_none=skip_none)
        )
        return self

    def process(self, item: T) -> T | None:
        """Run a single item through all pipeline stages.

        Returns the transformed item, or None if any stage filtered it out.
        """
        current = item
        for stage in self._stages:
            current = stage.transform(current)
            if current is None and stage.skip_none:
                return None
        return current

    def process_batch(self, items: list[T]) -> list:
        """Process a batch of items, filtering out None results."""
        return [r for item in items if (r := self.process(item)) is not None]

    @property
    def stage_names(self) -> list[str]:
        """Return the names of all registered stages."""
        return [s.name for s in self._stages]


def content_hash(data: str, algorithm: str = "sha256") -> str:
    """Compute a hex digest of the given string content.

    Args:
        data: The string to hash.
        algorithm: Hash algorithm name (default: sha256).

    Returns:
        Hex-encoded digest string.
    """
    h = hashlib.new(algorithm)
    h.update(data.encode("utf-8"))
    return h.hexdigest()


def chunk_iterator(items: list[T], chunk_size: int) -> Iterator[list[T]]:
    """Yield successive chunks of the given size from items.

    The last chunk may be shorter than chunk_size if the input length
    is not evenly divisible.

    Args:
        items: The list to chunk.
        chunk_size: Maximum items per chunk (must be positive).

    Yields:
        Lists of up to chunk_size elements.
    """
    if chunk_size <= 0:
        raise ValueError(f"Chunk size must be positive, got {chunk_size}")
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def exponential_moving_average(
    values: list[float], alpha: float = 0.3
) -> list[float]:
    """Compute the exponential moving average of a time series.

    The EMA gives exponentially decreasing weight to older observations.
    A higher alpha discounts older values faster (more responsive to changes).

    Args:
        values: Input time series.
        alpha: Smoothing factor in (0, 1]. Higher = more weight on recent values.

    Returns:
        EMA series of the same length as input.
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"Alpha must be in (0, 1], got {alpha}")
    if not values:
        return []
    result = [values[0]]
    for v in values[1:]:
        result.append(alpha * v + (1 - alpha) * result[-1])
    return result


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile of a list of values using linear interpolation.

    Args:
        values: Non-empty list of numeric values.
        p: Percentile in [0, 100].

    Returns:
        The interpolated percentile value.
    """
    if not values:
        raise ValueError("Cannot compute percentile of empty list")
    if not 0 <= p <= 100:
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (p / 100) * (len(sorted_vals) - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


class RateLimiter:
    """Token bucket rate limiter for controlling throughput.

    Allows up to `capacity` operations in any window of `refill_interval`
    seconds. Tokens are consumed on each call to `acquire()` and refilled
    at a constant rate.
    """

    def __init__(self, capacity: int, refill_rate: float) -> None:
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")
        if refill_rate <= 0:
            raise ValueError(f"Refill rate must be positive, got {refill_rate}")
        self._capacity = capacity
        self._tokens = float(capacity)
        self._refill_rate = refill_rate
        self._last_refill: float = 0.0

    def _refill(self, now: float) -> None:
        """Refill tokens based on elapsed time."""
        if self._last_refill == 0.0:
            self._last_refill = now
            return
        elapsed = now - self._last_refill
        self._tokens = min(
            self._capacity, self._tokens + elapsed * self._refill_rate
        )
        self._last_refill = now

    def try_acquire(self, now: float, tokens: int = 1) -> bool:
        """Try to consume tokens. Returns True if successful."""
        self._refill(now)
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    @property
    def available(self) -> float:
        """Current number of available tokens (may be fractional)."""
        return self._tokens
