"""Protecting the server from too many requests. All of this is in this process's memory: run ONE server process (see the notes in app.py)."""
import threading
import time
from collections import deque


class RateLimiter:
    """At most `limit` requests per `window_seconds` for each key (a user name, or an address plus a user name)."""

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_seconds, clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()
        self._calls = 0

    def check(self, key: str) -> float:
        """0.0 if the request may go ahead (and is counted); otherwise how many seconds until it could."""
        with self._lock:
            now = self.clock()
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(0.001, self.window - (now - hits[0]))
            hits.append(now)
            self._calls += 1
            if self._calls % 500 == 0:                      # now and then, forget keys that have gone quiet
                for stale in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window]:
                    del self._hits[stale]
            return 0.0
