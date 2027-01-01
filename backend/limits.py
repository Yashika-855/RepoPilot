"""Usage limits for a public deployment.

Every value can be changed with an environment variable. For the "per hour" and
"per day" limits, 0 switches the limit off (useful on your own computer).
Counts are kept in memory, so they start again when the server restarts.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque

HOUR = 3600
DAY = 24 * HOUR


def setting(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


MAX_QUESTION_CHARS = setting("MAX_QUESTION_CHARS", 500)
MAX_REPO_MB = setting("MAX_REPO_MB", 20)
MAX_REPO_FILES = setting("MAX_REPO_FILES", 500)


class LimitReached(Exception):
    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after


_lock = threading.Lock()
_events: dict[tuple[str, str], deque] = {}  # (kind, who) -> times of use


def _wait_text(seconds: float) -> str:
    minutes = max(1, math.ceil(seconds / 60))
    if minutes < 60:
        return f"about {minutes} minute(s)"
    return f"about {math.ceil(minutes / 60)} hour(s)"


def _take(kind: str, visitor: str, rules: list[tuple[str, int, int, str]]) -> None:
    """Count one use, unless any rule is already full. rules: (who, limit, window, message)."""
    now = time.monotonic()
    with _lock:
        used = []
        for who, limit, window, message in rules:
            if limit <= 0:
                continue
            times = _events.setdefault((kind, who), deque())
            while times and now - times[0] >= window:
                times.popleft()
            if len(times) >= limit:
                wait = window - (now - times[0])
                raise LimitReached(f"{message} Try again in {_wait_text(wait)}.", math.ceil(wait))
            used.append(times)
        for times in used:
            times.append(now)
        if len(_events) > 5000:  # forget visitors who have not been back for a day
            for key in [k for k, v in _events.items() if not v or now - v[-1] >= DAY]:
                del _events[key]


def take_question(visitor: str) -> None:
    per_hour = setting("QUESTIONS_PER_HOUR", 5)
    per_day = setting("QUESTIONS_PER_DAY", 20)
    _take("question", visitor, [
        (f"visitor:{visitor}", per_hour, HOUR, f"You have used your {per_hour} questions for this hour."),
        ("everyone", per_day, DAY, "This demo has used all its free model requests for today."),
    ])


def take_ingest(visitor: str) -> None:
    per_hour = setting("INGESTS_PER_HOUR", 3)
    per_day = setting("INGESTS_PER_DAY", 30)
    _take("ingest", visitor, [
        (f"visitor:{visitor}", per_hour, HOUR,
         f"You have analyzed {per_hour} repositories in this hour, which is the limit."),
        ("everyone", per_day, DAY, "This demo has analyzed as many repositories as it can for today."),
    ])


def reset() -> None:
    with _lock:
        _events.clear()
