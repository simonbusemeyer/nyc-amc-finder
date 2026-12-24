from __future__ import annotations

import asyncio
import email.utils
import inspect
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Any, TypeVar

import httpx

from src.discovery.showtime_fetcher import ShowtimeFetchError, WAFBlockedError

T = TypeVar("T")

_RETRYABLE_STATUS_CODES = frozenset({403, 429})


class WAFChallengeError(WAFBlockedError):
    """Raised when AMC or its WAF/Queue-it layer blocks or stalls a request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        theater_slug: str = "",
        showtime_id: str | None = None,
        body: str = "",
        reason: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, theater_slug=theater_slug)
        self.showtime_id = showtime_id
        self.body = body
        self.reason = reason or message
        self.retry_after = retry_after


class CircuitBreakerOpenError(ShowtimeFetchError):
    """Raised when a theater's circuit breaker is open after repeated WAF/5xx errors."""

    def __init__(self, theater_slug: str, message: str | None = None) -> None:
        super().__init__(
            message or f"Circuit breaker open for theater '{theater_slug}'"
        )
        self.theater_slug = theater_slug


class SeatFetchCapExceededError(ShowtimeFetchError):
    """Raised when Stage 3 seat-map fetches reach the configured max_seat_fetches cap."""

    def __init__(self, max_seat_fetches: int) -> None:
        super().__init__(f"Seat fetch cap exceeded ({max_seat_fetches})")
        self.max_seat_fetches = max_seat_fetches


def _is_retryable_status(status_code: Any) -> bool:
    return (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
        and (status_code in _RETRYABLE_STATUS_CODES or status_code >= 500)
    )


def _is_retryable_challenge(
    exc: BaseException,
    *,
    retry_on_timeout: bool = True,
) -> bool:
    if isinstance(
        exc,
        (
            asyncio.CancelledError,
            KeyboardInterrupt,
            SystemExit,
            CircuitBreakerOpenError,
            SeatFetchCapExceededError,
        ),
    ):
        return False

    if isinstance(exc, (WAFBlockedError, WAFChallengeError)):
        return True

    if isinstance(exc, httpx.HTTPStatusError):
        return _is_retryable_status(exc.response.status_code)

    if retry_on_timeout and (
        isinstance(exc, TimeoutError) or exc.__class__.__name__ == "TimeoutError"
    ):
        return True

    status_code = getattr(exc, "status_code", None)
    if _is_retryable_status(status_code):
        return True

    return False


def _parse_retry_after_header(raw_value: Any) -> float | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, (int, float)):
        return float(raw_value) if raw_value >= 0 else None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        return seconds if seconds >= 0 else None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _extract_retry_after(exc: BaseException) -> float | None:
    direct = getattr(exc, "retry_after", None)
    parsed = _parse_retry_after_header(direct)
    if parsed is not None:
        return parsed

    for container in (getattr(exc, "headers", None), getattr(getattr(exc, "response", None), "headers", None)):
        if isinstance(container, Mapping):
            for key, val in container.items():
                if str(key).casefold() == "retry-after":
                    parsed = _parse_retry_after_header(val)
                    if parsed is not None:
                        return parsed
    return None


class RateGovernor:
    """Anti-bot concurrency, jitter, exponential backoff, circuit breaker, and fetch cap governor."""

    def __init__(
        self,
        *,
        max_concurrency: int = 3,
        min_jitter_s: float = 2.5,
        max_jitter_s: float = 6.0,
        max_retries: int = 3,
        base_backoff_s: float = 2.0,
        max_backoff_s: float = 30.0,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_cooldown_s: float = 60.0,
        max_seat_fetches: int = 40,
        retry_on_timeout: bool = True,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | Callable[[float, float], float] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        on_challenge: Callable[[str, BaseException, int], Awaitable[None] | None] | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if min_jitter_s < 0 or max_jitter_s < min_jitter_s:
            raise ValueError("Invalid jitter bounds: require 0 <= min_jitter_s <= max_jitter_s")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if base_backoff_s < 0 or max_backoff_s < 0:
            raise ValueError("Backoff bounds must be >= 0")
        if circuit_breaker_threshold < 1:
            raise ValueError("circuit_breaker_threshold must be >= 1")
        if max_seat_fetches < 0:
            raise ValueError("max_seat_fetches must be >= 0")

        self.max_concurrency: int = min(max_concurrency, 3)
        self._min_jitter_s = float(min_jitter_s)
        self._max_jitter_s = float(max_jitter_s)
        self._max_retries = int(max_retries)
        self._base_backoff_s = float(base_backoff_s)
        self._max_backoff_s = float(max_backoff_s)
        self._circuit_breaker_threshold = int(circuit_breaker_threshold)
        self._circuit_breaker_cooldown_s = float(circuit_breaker_cooldown_s)
        self._max_seat_fetches = int(max_seat_fetches)
        self._retry_on_timeout = bool(retry_on_timeout)
        self._sleep = sleep_fn
        self._rng = rng if rng is not None else random.Random()
        self._clock_fn = clock_fn
        self._on_challenge = on_challenge

        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._seat_fetches_reserved: int = 0
        self._consecutive_failures: dict[str, int] = {}
        self._circuit_opened_at: dict[str, float] = {}

    @property
    def max_seat_fetches(self) -> int:
        return self._max_seat_fetches

    @property
    def seat_fetches_used(self) -> int:
        return self._seat_fetches_reserved

    @property
    def remaining_seat_fetches(self) -> int:
        return max(0, self._max_seat_fetches - self._seat_fetches_reserved)

    def _uniform(self, low: float, high: float) -> float:
        if low >= high:
            return low
        if callable(self._rng):
            return float(self._rng(low, high))
        return float(self._rng.uniform(low, high))

    @staticmethod
    def _normalize_slug(theater_slug: str) -> str:
        return theater_slug.strip().casefold()

    def try_reserve_seat_fetch(self) -> bool:
        if self._seat_fetches_reserved >= self._max_seat_fetches:
            return False
        self._seat_fetches_reserved += 1
        return True

    def is_circuit_open(self, theater_slug: str) -> bool:
        slug = self._normalize_slug(theater_slug)
        opened_at = self._circuit_opened_at.get(slug)
        if opened_at is None:
            return False
        if self._circuit_breaker_cooldown_s <= 0:
            return True
        return (self._clock_fn() - opened_at) < self._circuit_breaker_cooldown_s

    def reset_circuit(self, theater_slug: str | None = None) -> None:
        if theater_slug is None:
            self._consecutive_failures.clear()
            self._circuit_opened_at.clear()
            return
        slug = self._normalize_slug(theater_slug)
        self._consecutive_failures.pop(slug, None)
        self._circuit_opened_at.pop(slug, None)

    async def _notify_challenge(self, theater_slug: str, exc: BaseException, failures: int) -> None:
        if self._on_challenge is None:
            return
        res = self._on_challenge(theater_slug, exc, failures)
        if inspect.isawaitable(res):
            await res

    def _compute_backoff(self, attempt: int, exc: BaseException) -> float:
        if self._base_backoff_s <= 0:
            backoff = 0.0
        else:
            raw = self._base_backoff_s * (2**attempt)
            jitter = self._uniform(0.0, 0.5)
            backoff = min(self._max_backoff_s, raw) + jitter
            if self._max_backoff_s > 0:
                backoff = min(self._max_backoff_s, backoff)

        retry_after = _extract_retry_after(exc)
        if retry_after is not None and retry_after > 0:
            capped_ra = min(self._max_backoff_s, retry_after) if self._max_backoff_s > 0 else retry_after
            backoff = max(backoff, capped_ra)
        return backoff

    async def execute(
        self,
        theater_slug: str,
        op: Callable[[], Awaitable[T]],
        *,
        is_seat_fetch: bool = False,
        reserved: bool = False,
    ) -> T:
        slug = self._normalize_slug(theater_slug)
        if self.is_circuit_open(slug):
            raise CircuitBreakerOpenError(theater_slug)

        if is_seat_fetch and not reserved:
            if not self.try_reserve_seat_fetch():
                raise SeatFetchCapExceededError(self._max_seat_fetches)

        last_exc: BaseException | None = None
        for attempt in range(self._max_retries + 1):
            if self.is_circuit_open(slug):
                raise CircuitBreakerOpenError(theater_slug)

            async with self._semaphore:
                jitter = self._uniform(self._min_jitter_s, self._max_jitter_s)
                if jitter > 0:
                    await self._sleep(jitter)

                try:
                    result = await op()
                except BaseException as exc:
                    if not _is_retryable_challenge(exc, retry_on_timeout=self._retry_on_timeout):
                        raise

                    failures = self._consecutive_failures.get(slug, 0) + 1
                    self._consecutive_failures[slug] = failures
                    last_exc = exc

                    if failures >= self._circuit_breaker_threshold:
                        self._circuit_opened_at[slug] = self._clock_fn()
                        await self._notify_challenge(theater_slug, exc, failures)
                        raise

                    await self._notify_challenge(theater_slug, exc, failures)
                else:
                    self._consecutive_failures[slug] = 0
                    self._circuit_opened_at.pop(slug, None)
                    return result

            if attempt < self._max_retries:
                backoff = self._compute_backoff(attempt, last_exc)
                if backoff > 0:
                    await self._sleep(backoff)

        assert last_exc is not None
        raise last_exc
