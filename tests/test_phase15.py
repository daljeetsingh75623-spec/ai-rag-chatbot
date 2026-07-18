"""Tests for Phase 15: Performance Optimization."""
from src.embeddings.cache import EmbeddingCache
from src.errors.timing import StepTimer, timed
import time


class TestEmbeddingCache:
    """Test the LRU embedding cache."""

    def test_put_and_get(self):
        cache = EmbeddingCache(max_size=10)
        cache.put("hello", [0.1, 0.2])
        assert cache.get("hello") == [0.1, 0.2]

    def test_miss_returns_none(self):
        cache = EmbeddingCache()
        assert cache.get("nonexistent") is None

    def test_same_text_returns_same_hash(self):
        cache = EmbeddingCache()
        assert cache._hash("test") == cache._hash("test")

    def test_different_text_different_hash(self):
        cache = EmbeddingCache()
        assert cache._hash("a") != cache._hash("b")

    def test_lru_eviction(self):
        cache = EmbeddingCache(max_size=2)
        cache.put("a", [1.0])
        cache.put("b", [2.0])
        cache.put("c", [3.0])  # should evict "a"
        assert cache.get("a") is None
        assert cache.get("b") == [2.0]
        assert cache.get("c") == [3.0]

    def test_update_existing_key(self):
        cache = EmbeddingCache(max_size=2)
        cache.put("a", [1.0])
        cache.put("a", [2.0])
        assert cache.get("a") == [2.0]
        assert cache.size == 1

    def test_lru_order_on_get(self):
        cache = EmbeddingCache(max_size=2)
        cache.put("a", [1.0])
        cache.put("b", [2.0])
        cache.get("a")  # refresh "a"
        cache.put("c", [3.0])  # should evict "b" not "a"
        assert cache.get("a") == [1.0]
        assert cache.get("b") is None

    def test_stats(self):
        cache = EmbeddingCache()
        cache.put("x", [1.0])
        cache.get("x")  # hit
        cache.get("y")  # miss
        stats = cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == "50.0%"
        assert stats["cached_items"] == 1

    def test_clear(self):
        cache = EmbeddingCache()
        cache.put("x", [1.0])
        cache.clear()
        assert cache.get("x") is None
        assert cache.size == 0


class TestStepTimer:
    """Test the StepTimer utility."""

    def test_timer_records_steps(self):
        timer = StepTimer("test")
        time.sleep(0.01)
        timer.step("step1")
        time.sleep(0.01)
        timer.step("step2")
        summary = timer.summary()
        assert summary["pipeline"] == "test"
        assert "step1" in summary["steps"]
        assert "step2" in summary["steps"]
        assert "total_ms" in summary

    def test_timer_total_positive(self):
        timer = StepTimer("test")
        time.sleep(0.01)
        timer.step("s1")
        summary = timer.summary()
        assert float(summary["total_ms"]) > 0


class TestTimedContextManager:
    """Test the timed context manager."""

    def test_timed_doesnt_raise(self):
        with timed("test_op"):
            time.sleep(0.01)

    def test_timed_completes(self):
        with timed("fast"):
            pass
