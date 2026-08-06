"""The brake, written before the engine (guide 2.5).

Free API tiers cut you off if you hammer them. Every outbound call in this
package goes through a :class:`RateLimiter`.
"""

from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    """Never exceed ``per_sec`` calls in any rolling one-second window.

    Thread-safe, so a limiter can be shared by parallel collectors without two
    workers racing past the cap.
    """

    def __init__(self, per_sec: float = 3.0):
        if per_sec <= 0:
            raise ValueError("per_sec must be positive")
        self.per_sec = per_sec
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.time()
            while self._calls and now - self._calls[0] > 1.0:
                self._calls.popleft()
            if len(self._calls) >= self.per_sec:
                sleep_for = 1.0 - (now - self._calls[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.time()
                while self._calls and now - self._calls[0] > 1.0:
                    self._calls.popleft()
            self._calls.append(time.time())

    def __call__(self) -> None:
        self.wait()
