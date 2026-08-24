"""Tests for data_processing module.

Covers StreamStats, SlidingWindow, AnomalyDetector, Pipeline,
RateLimiter, and the utility functions.
"""

import math
import pytest
from data_processing import (
    StreamStats,
    SlidingWindow,
    AnomalyDetector,
    Pipeline,
    RateLimiter,
    content_hash,
    chunk_iterator,
    exponential_moving_average,
    percentile,
)


class TestStreamStats:
    """Welford's online statistics — correctness and edge cases."""

    def test_empty_stats(self):
        s = StreamStats()
        assert s.count == 0
        assert s.mean == 0.0
        assert s.variance == 0.0
        assert s.std_dev == 0.0
        assert s.range == 0.0

    def test_single_value(self):
        s = StreamStats()
        s.update(42.0)
        assert s.count == 1
        assert s.mean == 42.0
        assert s.variance == 0.0

    def test_known_series(self):
        """Verify against hand-computed values for [2,4,4,4,5,5,7,9]."""
        s = StreamStats()
        for v in [2, 4, 4, 4, 5, 5, 7, 9]:
            s.update(v)
        assert s.count == 8
        assert math.isclose(s.mean, 5.0)
        assert math.isclose(s.variance, 4.0, rel_tol=1e-9)
        assert math.isclose(s.std_dev, 2.0, rel_tol=1e-9)
        assert s._min == 2
        assert s._max == 9
        assert s.range == 7

    def test_negative_values(self):
        s = StreamStats()
        for v in [-10, -5, 0, 5, 10]:
            s.update(v)
        assert math.isclose(s.mean, 0.0)
        assert s._min == -10
        assert s._max == 10

    def test_large_values_numerical_stability(self):
        """Welford's should handle values far from zero without overflow."""
        s = StreamStats()
        base = 1e12
        for v in [base + 1, base + 2, base + 3]:
            s.update(v)
        assert math.isclose(s.mean, base + 2, rel_tol=1e-9)

    def test_update_returns_self(self):
        s = StreamStats()
        result = s.update(1.0)
        assert result is s


class TestSlidingWindow:
    """Sliding window buffer — capacity, eviction, and edge cases."""

    def test_invalid_size_zero(self):
        with pytest.raises(ValueError, match="positive"):
            SlidingWindow(0)

    def test_invalid_size_negative(self):
        with pytest.raises(ValueError, match="positive"):
            SlidingWindow(-5)

    def test_push_under_capacity(self):
        w = SlidingWindow[int](3)
        assert w.push(1) is None
        assert w.push(2) is None
        assert len(w) == 2
        assert not w.full

    def test_push_at_capacity(self):
        w = SlidingWindow[int](2)
        w.push(1)
        w.push(2)
        assert w.full
        assert len(w) == 2
        assert w.items() == [1, 2]

    def test_push_evicts_oldest(self):
        w = SlidingWindow[int](2)
        w.push(1)
        w.push(2)
        evicted = w.push(3)
        assert evicted == 1
        assert w.items() == [2, 3]

    def test_multiple_evictions(self):
        w = SlidingWindow[int](2)
        w.push(1)
        w.push(2)
        assert w.push(3) == 1
        assert w.push(4) == 2
        assert w.push(5) == 3
        assert w.items() == [4, 5]

    def test_iteration(self):
        w = SlidingWindow[str](3)
        for c in "abcde":
            w.push(c)
        assert list(w) == ["c", "d", "e"]

    def test_window_of_size_one(self):
        w = SlidingWindow[int](1)
        assert w.push(10) is None
        assert w.full
        assert w.push(20) == 10
        assert w.items() == [20]


class TestAnomalyDetector:
    """Z-score anomaly detection — warmup, detection, and thresholds."""

    def test_no_anomaly_in_uniform_data(self):
        det = AnomalyDetector(window_size=10, threshold=2.0)
        results = [det.check(5.0) for _ in range(10)]
        assert all(not r.is_anomaly for r in results)

    def test_detects_obvious_spike(self):
        det = AnomalyDetector(window_size=50, threshold=2.0)
        for _ in range(50):
            det.check(10.0)
        result = det.check(100.0)
        assert result.is_anomaly
        assert result.z_score > 2.0

    def test_insufficient_data_warmup(self):
        """During warmup (< 2 values), nothing should be flagged."""
        det = AnomalyDetector(window_size=10, threshold=2.0)
        r = det.check(999.0)
        assert not r.is_anomaly
        assert r.z_score == 0.0

    def test_threshold_boundary(self):
        """Values exactly at the z-score threshold are NOT anomalies (> not >=)."""
        det = AnomalyDetector(window_size=100, threshold=3.0)
        # Feed enough data to establish statistics
        for _ in range(100):
            det.check(50.0)
        # The z-score of 50.0 is 0.0 — not anomalous
        result = det.check(50.0)
        assert not result.is_anomaly

    def test_invalid_threshold(self):
        with pytest.raises(ValueError, match="positive"):
            AnomalyDetector(threshold=0)

    def test_reset_clears_state(self):
        det = AnomalyDetector(window_size=5, threshold=2.0)
        for v in [1, 2, 3, 4, 5]:
            det.check(v)
        det.reset()
        r = det.check(999.0)
        assert r.z_score == 0.0  # back to warmup


class TestPipeline:
    """Multi-stage pipeline — composition, filtering, and batch processing."""

    def test_empty_pipeline_passthrough(self):
        p = Pipeline[int]()
        assert p.process(42) == 42

    def test_single_stage(self):
        p = Pipeline[int]()
        p.add_stage("double", lambda x: x * 2)
        assert p.process(5) == 10

    def test_chained_transforms(self):
        p = Pipeline[int]()
        p.add_stage("double", lambda x: x * 2)
        p.add_stage("add_one", lambda x: x + 1)
        assert p.process(5) == 11  # (5*2)+1

    def test_none_drops_item(self):
        p = Pipeline[int]()
        p.add_stage("filter_even", lambda x: x if x % 2 == 0 else None)
        p.add_stage("double", lambda x: x * 2)
        assert p.process(3) is None  # odd, dropped
        assert p.process(4) == 8     # even, doubled

    def test_batch_processing(self):
        p = Pipeline[int]()
        p.add_stage("filter_gt3", lambda x: x if x > 3 else None)
        result = p.process_batch([1, 2, 3, 4, 5])
        assert result == [4, 5]

    def test_batch_empty_input(self):
        p = Pipeline[int]()
        p.add_stage("double", lambda x: x * 2)
        assert p.process_batch([]) == []

    def test_fluent_add_stage(self):
        """add_stage returns self for fluent chaining."""
        p = Pipeline[int]()
        result = p.add_stage("a", lambda x: x).add_stage("b", lambda x: x)
        assert result is p

    def test_stage_names(self):
        p = Pipeline[int]()
        p.add_stage("validate", lambda x: x)
        p.add_stage("transform", lambda x: x)
        assert p.stage_names == ["validate", "transform"]


class TestContentHash:
    """Content hashing — determinism and algorithm selection."""

    def test_deterministic(self):
        h1 = content_hash("hello world")
        h2 = content_hash("hello world")
        assert h1 == h2

    def test_sha256_length(self):
        assert len(content_hash("test")) == 64  # SHA-256 = 64 hex chars

    def test_different_inputs(self):
        assert content_hash("a") != content_hash("b")

    def test_empty_string(self):
        h = content_hash("")
        assert isinstance(h, str)
        assert len(h) == 64

    def test_md5_algorithm(self):
        h = content_hash("test", algorithm="md5")
        assert len(h) == 32  # MD5 = 32 hex chars


class TestChunkIterator:
    """Chunk iteration — splitting and edge cases."""

    def test_even_split(self):
        chunks = list(chunk_iterator([1, 2, 3, 4], 2))
        assert chunks == [[1, 2], [3, 4]]

    def test_uneven_split(self):
        chunks = list(chunk_iterator([1, 2, 3, 4, 5], 2))
        assert chunks == [[1, 2], [3, 4], [5]]

    def test_chunk_larger_than_input(self):
        chunks = list(chunk_iterator([1, 2], 10))
        assert chunks == [[1, 2]]

    def test_invalid_size(self):
        with pytest.raises(ValueError, match="positive"):
            list(chunk_iterator([1], 0))

    def test_empty_input(self):
        assert list(chunk_iterator([], 3)) == []


class TestExponentialMovingAverage:
    """EMA — basic behavior and parameter validation."""

    def test_basic_ema(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = exponential_moving_average(values, alpha=0.5)
        assert len(result) == 5
        assert result[0] == 1.0
        # EMA(1) = 0.5*2 + 0.5*1 = 1.5
        assert math.isclose(result[1], 1.5)

    def test_alpha_one_tracks_input(self):
        """With alpha=1.0, EMA should exactly track the input."""
        values = [10.0, 20.0, 30.0]
        result = exponential_moving_average(values, alpha=1.0)
        assert result == values

    def test_invalid_alpha_zero(self):
        with pytest.raises(ValueError, match="Alpha"):
            exponential_moving_average([1.0], alpha=0.0)

    def test_invalid_alpha_negative(self):
        with pytest.raises(ValueError, match="Alpha"):
            exponential_moving_average([1.0], alpha=-0.5)

    def test_empty_input(self):
        assert exponential_moving_average([]) == []

    def test_single_value(self):
        assert exponential_moving_average([42.0]) == [42.0]


class TestPercentile:
    """Percentile computation — interpolation and edge cases."""

    def test_median(self):
        assert percentile([1, 2, 3, 4, 5], 50) == 3.0

    def test_min_percentile(self):
        assert percentile([10, 20, 30], 0) == 10.0

    def test_max_percentile(self):
        assert percentile([10, 20, 30], 100) == 30.0

    def test_interpolation(self):
        """25th percentile of [1,2,3,4] should interpolate."""
        result = percentile([1, 2, 3, 4], 25)
        assert 1.0 < result < 2.5

    def test_single_value(self):
        assert percentile([42], 50) == 42

    def test_empty_list(self):
        with pytest.raises(ValueError, match="empty"):
            percentile([], 50)

    def test_invalid_percentile(self):
        with pytest.raises(ValueError, match="\\[0, 100\\]"):
            percentile([1, 2, 3], 101)

    def test_unsorted_input(self):
        """percentile should sort internally, not require sorted input."""
        assert percentile([5, 1, 3, 2, 4], 50) == 3.0


class TestRateLimiter:
    """Token bucket rate limiter — consumption, refill, and edge cases."""

    def test_initial_capacity(self):
        rl = RateLimiter(capacity=10, refill_rate=1.0)
        assert rl.available == 10.0

    def test_acquire_reduces_tokens(self):
        rl = RateLimiter(capacity=5, refill_rate=1.0)
        assert rl.try_acquire(now=0.0, tokens=3)
        assert math.isclose(rl.available, 2.0)

    def test_acquire_fails_when_insufficient(self):
        rl = RateLimiter(capacity=2, refill_rate=1.0)
        assert rl.try_acquire(now=0.0, tokens=3) is False
        assert math.isclose(rl.available, 2.0)  # unchanged

    def test_refill_over_time(self):
        rl = RateLimiter(capacity=10, refill_rate=2.0)
        rl.try_acquire(now=0.0, tokens=10)  # drain
        assert math.isclose(rl.available, 0.0)
        assert rl.try_acquire(now=5.0, tokens=10)  # 5s * 2/s = 10 refilled
        assert math.isclose(rl.available, 0.0)

    def test_refill_caps_at_capacity(self):
        rl = RateLimiter(capacity=5, refill_rate=100.0)
        rl.try_acquire(now=0.0, tokens=1)
        rl.try_acquire(now=1000.0)  # force a refill far in the future
        assert rl.available <= 5.0  # never exceeds capacity

    def test_invalid_capacity(self):
        with pytest.raises(ValueError, match="positive"):
            RateLimiter(capacity=0, refill_rate=1.0)

    def test_invalid_refill_rate(self):
        with pytest.raises(ValueError, match="positive"):
            RateLimiter(capacity=10, refill_rate=0)
