"""Turns "bytes done" reports into a percentage and an estimate of the time left."""
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Progress:
    done_gb: float
    total_gb: float
    percent: int
    seconds_left: float | None      # None = too early to tell


class ProgressMeter:
    """The speed is that of the last few seconds, so the estimate follows a connection that slows down."""
    def __init__(self, window_seconds=15, clock=time.monotonic):
        self._window, self._clock = window_seconds, clock
        self._reports = deque()     # (time, bytes done)

    def update(self, done, total):
        now = self._clock()
        self._reports.append((now, done))
        while now - self._reports[0][0] > self._window and len(self._reports) > 2:
            self._reports.popleft()
        start, done_then = self._reports[0]
        seconds_left = None
        if now - start >= 1 and done > done_then:
            seconds_left = (total - done) * (now - start) / (done - done_then)
        return Progress(done / 1e9, total / 1e9, 100 * done // max(total, 1), seconds_left)
