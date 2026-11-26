"""Bounded single-flight work cache; never serves expired results."""
from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock
from time import monotonic

class BusyError(RuntimeError):
    pass

class WorkCache:
    def __init__(self, capacity=128, workers=2):
        self.capacity, self.workers = capacity, workers
        self.lock = Lock()
        self.cache, self.pending = OrderedDict(), {}
        self.counts = dict(hits=0, misses=0, shared=0, rejected=0, completed=0, failed=0, compute_seconds=0.)

    def run(self, key, ttl, fn):
        with self.lock:
            hit = self.cache.get(key)
            if hit and monotonic()-hit[0] < ttl:
                self.cache.move_to_end(key)
                self.counts['hits'] += 1
                return hit[1]
            future = self.pending.get(key)
            owner = future is None
            if owner:
                if len(self.pending) >= self.workers:
                    self.counts['rejected'] += 1
                    raise BusyError('Analysis capacity is busy. Retry in a few seconds.')
                future = self.pending[key] = Future()
                self.counts['misses'] += 1
            else:
                self.counts['shared'] += 1
        if not owner:
            return future.result()
        start = monotonic()
        try:
            value = fn()
            with self.lock:
                self.cache[key] = (monotonic(), value)
                self.cache.move_to_end(key)
                while len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
                self.counts['completed'] += 1
            future.set_result(value)
            return value
        except BaseException as exc:
            with self.lock:
                self.counts['failed'] += 1
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.pending.pop(key, None)
                self.counts['compute_seconds'] += monotonic()-start

    def status(self):
        with self.lock:
            return dict(self.counts, active=len(self.pending), cached=len(self.cache), capacity=self.capacity, workers=self.workers)
