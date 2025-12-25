import threading
import time

class RateLimiter:
    def __init__(self, max_concurrent: int, min_interval_sec: float):
        self.semaphore = threading.Semaphore(max_concurrent)
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._last_call = 0.0

    def acquire(self):
        self.semaphore.acquire()
        with self._lock:
            now = time.time()
            gap = now - self._last_call
            if gap < self.min_interval_sec:
                time.sleep(self.min_interval_sec - gap)
            self._last_call = time.time()

    def release(self):
        self.semaphore.release()
