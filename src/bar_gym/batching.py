"""Framework-agnostic dynamic micro-batching for concurrent GPU inference."""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Generic, Sequence, TypeVar

TIn = TypeVar('TIn')
TOut = TypeVar('TOut')


@dataclass
class BatcherStats:
    batches: int = 0
    items: int = 0
    total_batch_ms: float = 0.0
    total_wait_ms: float = 0.0
    max_batch_seen: int = 0

    @property
    def avg_batch_size(self) -> float:
        return self.items / self.batches if self.batches else 0.0

    @property
    def avg_batch_ms(self) -> float:
        return self.total_batch_ms / self.batches if self.batches else 0.0

    @property
    def avg_item_ms(self) -> float:
        return self.total_batch_ms / self.items if self.items else 0.0

    @property
    def avg_wait_ms(self) -> float:
        return self.total_wait_ms / self.items if self.items else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            'batches': self.batches,
            'items': self.items,
            'avg_batch_size': round(self.avg_batch_size, 2),
            'max_batch_seen': self.max_batch_seen,
            'avg_batch_ms': round(self.avg_batch_ms, 3),
            'avg_item_ms': round(self.avg_item_ms, 3),
            'avg_wait_ms': round(self.avg_wait_ms, 3),
        }


class DynamicMicroBatcher(Generic[TIn, TOut]):
    """Collects concurrent single-item inference requests into micro-batches on one dedicated thread.

    Benefits:
      1. Amortizes GPU kernel launch overhead across ``N`` concurrent Recoil environments.
      2. Guarantees all model execution happens on a single persistent worker thread (avoiding
         per-thread PyTorch/OpenMP thread-pool memory leaks on Windows).
      3. Isolates failures: if ``batch_fn`` raises, falls back to per-item evaluation if configured
         so one bad request never crashes sibling environments.
    """

    def __init__(
        self,
        batch_fn: Callable[[Sequence[TIn]], Sequence[TOut]],
        max_batch_size: int = 16,
        max_wait_ms: float = 2.0,
        fallback_single: bool = True,
        thread_name: str = 'bar-gym-batcher',
    ) -> None:
        self._batch_fn = batch_fn
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_s = max(0.0, float(max_wait_ms)) / 1000.0
        self.fallback_single = bool(fallback_single)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: list[tuple[TIn, Future[TOut], float]] = []
        self._closed = False
        self._stats = BatcherStats()
        self._thread = threading.Thread(target=self._loop, name=thread_name, daemon=True)
        self._thread.start()

    @property
    def stats(self) -> BatcherStats:
        with self._lock:
            return BatcherStats(
                batches=self._stats.batches,
                items=self._stats.items,
                total_batch_ms=self._stats.total_batch_ms,
                total_wait_ms=self._stats.total_wait_ms,
                max_batch_seen=self._stats.max_batch_seen,
            )

    def submit(self, item: TIn) -> Future[TOut]:
        fut: Future[TOut] = Future()
        now = time.perf_counter()
        with self._cond:
            if self._closed:
                fut.set_exception(RuntimeError('DynamicMicroBatcher is closed'))
                return fut
            self._queue.append((item, fut, now))
            self._cond.notify()
        return fut

    def infer(self, item: TIn, timeout: float | None = None) -> TOut:
        return self.submit(item).result(timeout=timeout)

    def _pop_batch(self) -> list[tuple[TIn, Future[TOut], float]]:
        with self._cond:
            while not self._queue and not self._closed:
                self._cond.wait()
            if not self._queue:
                return []
            if len(self._queue) < self.max_batch_size and self.max_wait_s > 0:
                deadline = time.perf_counter() + self.max_wait_s
                while len(self._queue) < self.max_batch_size and not self._closed:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=rem)
            batch = self._queue[: self.max_batch_size]
            del self._queue[: self.max_batch_size]
            return batch

    def _loop(self) -> None:
        while True:
            batch = self._pop_batch()
            if not batch:
                if self._closed:
                    return
                continue
            start = time.perf_counter()
            wait_ms = sum((start - ts) * 1000.0 for _, _, ts in batch)
            items = [it for it, _, _ in batch]
            try:
                outputs = list(self._batch_fn(items))
                if len(outputs) != len(items):
                    raise RuntimeError(f'batch_fn returned {len(outputs)} outputs for {len(items)} inputs')
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                for (_, fut, _), out in zip(batch, outputs):
                    if not fut.done():
                        fut.set_result(out)
                with self._lock:
                    self._stats.batches += 1
                    self._stats.items += len(items)
                    self._stats.total_batch_ms += elapsed_ms
                    self._stats.total_wait_ms += wait_ms
                    self._stats.max_batch_seen = max(self._stats.max_batch_seen, len(items))
            except Exception as exc:
                if self.fallback_single and len(items) > 1:
                    for item, fut, _ in batch:
                        if fut.done():
                            continue
                        try:
                            out_single = list(self._batch_fn([item]))
                            fut.set_result(out_single[0])
                        except Exception as item_exc:
                            fut.set_exception(item_exc)
                else:
                    for _, fut, _ in batch:
                        if not fut.done():
                            fut.set_exception(exc)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> 'DynamicMicroBatcher[TIn, TOut]':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
