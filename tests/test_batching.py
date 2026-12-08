"""Unit tests for bar_gym.batching DynamicMicroBatcher."""
import threading
import time

import pytest

from bar_gym.batching import DynamicMicroBatcher


def test_micro_batching_combines_concurrent_requests():
    batch_sizes = []

    def batch_fn(items):
        batch_sizes.append(len(items))
        time.sleep(0.005)
        return [x * 10 for x in items]

    with DynamicMicroBatcher(batch_fn, max_batch_size=8, max_wait_ms=10.0) as batcher:
        barrier = threading.Barrier(4)
        results = [None] * 4

        def worker(i):
            barrier.wait()
            results[i] = batcher.infer(i + 1)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert results == [10, 20, 30, 40]
        stats = batcher.stats
        assert stats.items == 4
        assert stats.max_batch_seen >= 2
        assert sum(batch_sizes) == 4


def test_micro_batcher_isolates_item_errors():
    def batch_fn(items):
        if any(x < 0 for x in items):
            raise ValueError('negative input')
        return [x + 1 for x in items]

    with DynamicMicroBatcher(batch_fn, max_batch_size=4, max_wait_ms=5.0, fallback_single=True) as batcher:
        f_ok = batcher.submit(5)
        f_bad = batcher.submit(-1)
        assert f_ok.result(timeout=5.0) == 6
        with pytest.raises(ValueError, match='negative input'):
            f_bad.result(timeout=5.0)
