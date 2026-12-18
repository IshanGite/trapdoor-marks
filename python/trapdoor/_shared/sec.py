"""Rate-limited SEC client for bulk downloads. The SEC allows 10 requests/second; the default here is 2."""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SEC_MAX_RPS = 10.0
DEFAULT_RPS = 2.0

UA_HELP = (
    'Set SEC_USER_AGENT to a name and contact email, e.g. SEC_USER_AGENT="Jane Doe research jane@example.com". '
    "The SEC rejects requests without one (https://www.sec.gov/os/accessing-edgar-data)."
)


class SecAccessError(RuntimeError):
    pass


def validate_user_agent(ua: str | None) -> str:
    if not ua or "@" not in ua or len(ua.split()) < 2:
        raise SecAccessError(UA_HELP)
    return ua


class RateLimiter:
    """Evenly spaced requests (token bucket with burst 1). Thread-safe.

    ``clock`` and ``sleep`` are injectable so tests can run on a fake clock."""

    def __init__(self, rate: float, clock=time.monotonic, sleep=time.sleep):
        if not 0 < rate <= SEC_MAX_RPS:
            raise ValueError(f"rate must be in (0, {SEC_MAX_RPS}], got {rate}")
        self.interval = 1.0 / rate
        self._clock, self._sleep = clock, sleep
        self._next = clock()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            wait = self._next - now
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            self._sleep(wait)


@dataclass(frozen=True)
class Download:
    url: str
    path: Path
    sha256: str
    bytes: int
    last_modified: str | None
    etag: str | None


class SecClient:
    def __init__(self, user_agent: str | None = None, rate: float = DEFAULT_RPS, retries: int = 5):
        self.user_agent = validate_user_agent(user_agent or os.environ.get("SEC_USER_AGENT"))
        self.limiter = RateLimiter(rate)
        self.retries = retries
        self.requests_sent = 0

    def _open(self, url: str):
        backoff = 0.5
        last: Exception | None = None
        for _ in range(self.retries):
            self.limiter.acquire()
            self.requests_sent += 1
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"})
            try:
                return urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code == 403 and b"Undeclared Automated Tool" in e.read():
                    raise SecAccessError(f"SEC rejected the User-Agent. {UA_HELP}") from e
                if e.code in (429, 500, 502, 503, 504):
                    retry_after = float(e.headers.get("Retry-After") or 0)
                    time.sleep(max(backoff, retry_after))
                    backoff *= 2
                    last = e
                    continue
                raise
            except (urllib.error.URLError, TimeoutError) as e:
                time.sleep(backoff)
                backoff *= 2
                last = e
        raise SecAccessError(f"gave up on {url}: {last}")

    def get_text(self, url: str) -> str:
        with self._open(url) as r:
            return r.read().decode("utf-8", errors="replace")

    def download(self, url: str, dest: Path) -> Download:
        """Stream to a temp file, hash while writing, then rename atomically."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
        h = hashlib.sha256()
        n = 0
        with self._open(url) as r, open(tmp, "wb") as f:
            headers = r.headers
            expected = headers.get("Content-Length")
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
                n += len(chunk)
            f.flush()
            os.fsync(f.fileno())
        if expected is not None and int(expected) != n:
            tmp.unlink(missing_ok=True)
            raise SecAccessError(f"truncated download of {url}: {n} of {expected} bytes")
        os.replace(tmp, dest)
        return Download(url, dest, h.hexdigest(), n, headers.get("Last-Modified"), headers.get("ETag"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
