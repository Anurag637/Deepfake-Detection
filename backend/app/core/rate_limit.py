from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, bucket: str, client_ip: str, limit: int, window_sec: float = 60.0) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        cutoff = now - window_sec
        key = f"{bucket}:{client_ip}"
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_sec - (now - dq[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded ({limit} requests per {int(window_sec)}s). Please slow down.",
                    headers={"Retry-After": str(retry_after)},
                )
            dq.append(now)


rate_limiter = SlidingWindowRateLimiter()


def client_ip_from_request(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if forwarded:
        return forwarded[:64]
    return request.client.host if request.client else "unknown"
