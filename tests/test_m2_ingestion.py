from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.config import Settings
from src.discovery.registry import load_registry
from src.discovery.showtime_fetcher import (
    PlaywrightShowtimeProvider,
    WAFBlockedError,
)
from src.ingestion import (
    BrowserPool,
    CircuitBreakerOpenError,
    RateGovernor,
    SchemaDriftError,
    SchemaGuard,
    SeatFetchCapExceededError,
    SeatFetchRequest,
    SeatMapExtractionError,
    SeatMapResult,
    WAFChallengeError,
    build_chrome_user_agent,
    cleanup_stale_singleton_locks,
    ensure_local_playwright_node,
    iter_seat_map_payloads,
    parse_proxy_url,
    stream_seat_maps,
    validate_seat_map,
)
from src.ingestion import browser_pool as bp_mod
from src.ingestion import rate_governor as rg_mod
from src.ingestion import xhr_interceptor as xi_mod
from src.models.schemas import SeatMapPayload

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# Offline Fakes / Helpers
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(
        self,
        url: str,
        *,
        status: int = 200,
        headers: Mapping[str, str] | None = None,
        body: str = "",
        delay_s: float = 0.0,
    ) -> None:
        self.url = url
        self.status = status
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self._body = body
        self._delay_s = delay_s

    async def text(self) -> str:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return self._body


class _FakePage:
    def __init__(
        self,
        *,
        responses: Sequence[_FakeResponse] | None = None,
        html: str = "<html><body></body></html>",
        goto_status: int | None = None,
        final_url: str | None = None,
        goto_error: BaseException | None = None,
    ) -> None:
        self._responses = list(responses or ())
        self._html = html
        self._goto_status = goto_status
        self._final_url = final_url
        self._goto_error = goto_error
        self._listeners: dict[str, list[Any]] = {}
        self.url = ""
        self.goto_calls: list[str] = []
        self.listener_events: list[str] = []
        self.closed = False

    def on(self, event: str, cb: Any) -> None:
        self._listeners.setdefault(event, []).append(cb)
        self.listener_events.append(f"on:{event}")

    def remove_listener(self, event: str, cb: Any) -> None:
        if event in self._listeners:
            self._listeners[event] = [f for f in self._listeners[event] if f is not cb]
        self.listener_events.append(f"remove:{event}")

    async def goto(self, url: str, **kwargs: Any) -> _FakeResponse | None:
        del kwargs
        self.goto_calls.append(url)
        self.url = self._final_url or url
        if self._goto_error is not None:
            raise self._goto_error
        for resp in self._responses:
            for cb in list(self._listeners.get("response", ())):
                cb(resp)
        if self._responses:
            return self._responses[0]
        if self._goto_status is not None:
            return _FakeResponse(self.url, status=self._goto_status, body=self._html)
        return _FakeResponse(self.url, status=200, body=self._html)

    async def content(self) -> str:
        return self._html

    def is_closed(self) -> bool:
        return self.closed

    async def close(self) -> None:
        self.closed = True


class _FakePool:
    def __init__(self, pages_by_id: Mapping[str, _FakePage] | None = None, default_page: _FakePage | None = None) -> None:
        self._pages_by_id = dict(pages_by_id or {})
        self._default_page = default_page
        self.closed_count = 0

    @contextlib.asynccontextmanager
    async def acquire_page(self):
        if self._default_page is not None:
            page = self._default_page
        else:
            raise AssertionError("Use _RoutingPool for per-showtime mapping")
        try:
            yield page
        finally:
            await page.close()
            self.closed_count += 1


class _RoutingPool:
    def __init__(self, page_factory: Any) -> None:
        self._page_factory = page_factory
        self.acquired_pages: list[Any] = []

    @contextlib.asynccontextmanager
    async def acquire_page(self):
        page = self._page_factory()
        self.acquired_pages.append(page)
        try:
            yield page
        finally:
            await page.close()


def _sample_layout(*, base: int = 0) -> dict[str, Any]:
    return {
        "rows": 2,
        "columns": 3,
        "error": None,
        "seats": [
            {
                "available": True,
                "row": base,
                "column": base,
                "name": "A1",
                "type": "CanReserve",
                "seatTier": "Preferred",
                "shouldDisplay": True,
            },
            {
                "available": True,
                "row": base,
                "column": base + 1,
                "name": "A2",
                "type": "LoveSeatLeft",
                "seatTier": "VIP",
                "shouldDisplay": True,
            },
            {
                "available": False,
                "row": base,
                "column": base + 2,
                "name": "A3",
                "type": "LoveSeatRight",
                "seatTier": "VIP",
                "shouldDisplay": True,
            },
            {
                "available": True,
                "row": base + 1,
                "column": base,
                "name": "B1",
                "type": "Wheelchair",
                "seatTier": "Regular",
                "shouldDisplay": True,
            },
            {
                "available": True,
                "row": base + 1,
                "column": base + 1,
                "name": "B2",
                "type": "Companion",
                "seatTier": "Regular",
                "shouldDisplay": True,
            },
            {
                "available": False,
                "row": base + 1,
                "column": base + 2,
                "name": "",
                "type": "NotASeat",
                "seatTier": "Regular",
                "shouldDisplay": False,
            },
        ],
    }


def _next_f_html(flight_payload: str) -> str:
    escaped = json.dumps(flight_payload)
    return f"<html><body><script>self.__next_f.push([1,{escaped}])</script></body></html>"


# ---------------------------------------------------------------------------
# Group 1 — SchemaGuard & validate_seat_map
# ---------------------------------------------------------------------------


def test_schema_guard_accepts_all_seat_types_tiers_and_bases(tmp_path: Path) -> None:
    for base in (0, 1):
        raw = {
            "showtime_id": f"st-{base}",
            "theatre_slug": "amc-lincoln-square-13",
            "seatingLayout": _sample_layout(base=base),
            "source": "rsc",
        }
        payload = validate_seat_map(raw, f"st-{base}", dead_letter_dir=tmp_path)
        assert isinstance(payload, SeatMapPayload)
        assert payload.rows == 2
        assert payload.columns == 3
        assert len(payload.seats) == 6
        assert {s.seat_tier for s in payload.seats} == {"Regular", "Preferred", "VIP"}
    assert list(tmp_path.iterdir()) == []


def test_schema_guard_unwraps_showtime_rsc_envelope(tmp_path: Path) -> None:
    raw = {
        "showtime": {
            "showtimeId": 987654,
            "auditorium": 12,
            "theatre": {"name": "AMC Lincoln Square 13", "slug": "amc-lincoln-square-13"},
            "attributes": {"edges": [{"node": {"code": "imaxwithlaseratamc"}}]},
            "showtimeHeaderInfoAttributes": {"edges": [{"node": {"name": "Reserved Seating"}}]},
            "seatingLayout": _sample_layout(base=1),
        }
    }
    payload = validate_seat_map(raw, "", dead_letter_dir=tmp_path)
    assert payload.showtime_id == "987654"
    assert payload.auditorium == "Auditorium 12"
    assert payload.theatre_slug == "amc-lincoln-square-13"
    assert payload.theatre_name == "AMC Lincoln Square 13"
    assert payload.attributes == ["imaxwithlaseratamc", "Reserved Seating"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["seatingLayout"].update({"rows": 0}),
        lambda d: d["seatingLayout"].update({"columns": 0}),
        lambda d: d["seatingLayout"].update({"seats": []}),
        lambda d: d["seatingLayout"].update({"error": "Showtime expired"}),
        lambda d: d["seatingLayout"].update({"rows": True}),
        lambda d: d["seatingLayout"].update({"columns": False}),
        lambda d: d["seatingLayout"]["seats"][0].update({"row": True}),
        lambda d: d["seatingLayout"]["seats"][0].update({"column": False}),
        lambda d: d["seatingLayout"]["seats"][0].update({"type": "ReclinerPod"}),
        lambda d: d["seatingLayout"]["seats"][0].update({"available": "true"}),
        lambda d: d["seatingLayout"]["seats"][0].update({"available": 1}),
        lambda d: d.pop("seatingLayout"),
    ],
)
def test_schema_guard_rejects_drift_and_writes_dead_letter(tmp_path: Path, mutator: Any) -> None:
    raw = {"showtime_id": "bad-101", "seatingLayout": _sample_layout(base=0)}
    mutator(raw)

    with pytest.raises(SchemaDriftError) as exc_info:
        validate_seat_map(raw, "bad-101", dead_letter_dir=tmp_path)

    err = exc_info.value
    assert err.showtime_id == "bad-101"
    assert err.dead_letter_path is not None
    assert err.dead_letter_path.is_file()
    assert err.dead_letter_path.parent == tmp_path.resolve()
    assert len(err.validation_errors) >= 1


def test_schema_guard_rejects_non_mapping_and_sanitizes_path_and_secrets(tmp_path: Path) -> None:
    with pytest.raises(SchemaDriftError) as non_map:
        validate_seat_map(["not", "a", "dict"], "../etc/passwd", dead_letter_dir=tmp_path)
    assert non_map.value.dead_letter_path is not None
    assert non_map.value.dead_letter_path.parent == tmp_path.resolve()
    assert ".." not in non_map.value.dead_letter_path.name

    dirty_payload = {
        "cookie": "__cf_bm=secretcookie; QueueITAccepted-123=tok",
        "authorization": "Bearer topsecret",
        "proxy_url": "http://alice:supersecret@proxy.example.com:8080",
        "redirect": "https://www.amctheatres.com/seats?queueittoken=qtok123&ok=1",
        "seatingLayout": {"rows": 0, "columns": 1, "seats": []},
    }
    with pytest.raises(SchemaDriftError) as secret_err:
        validate_seat_map(dirty_payload, "../../evil", dead_letter_dir=tmp_path)
    dl_text = secret_err.value.dead_letter_path.read_text(encoding="utf-8")
    assert "secretcookie" not in dl_text
    assert "topsecret" not in dl_text
    assert "supersecret" not in dl_text
    assert "qtok123" not in dl_text
    assert "[REDACTED]" in dl_text


# ---------------------------------------------------------------------------
# Group 2 — BrowserPool
# ---------------------------------------------------------------------------


def test_browser_pool_helpers_proxy_and_singleton_cleanup(tmp_path: Path) -> None:
    proxy = parse_proxy_url("http://user%401:p%40ss@proxy.local:8443")
    assert proxy == {"server": "http://proxy.local:8443", "username": "user@1", "password": "p@ss"}

    with pytest.raises(ValueError):
        parse_proxy_url("ftp://user:secret@bad.local:21")

    settings = Settings(
        base_dir=tmp_path,
        proxy_url="http://secretuser:secretpass@10.0.0.1:8080",
        browser_profile_dir=tmp_path / "profile",
        headless=True,
    )
    pool = BrowserPool.from_settings(settings)
    assert callable(pool.acquire_page)
    assert callable(pool.recycle_context)
    assert "secretuser" not in repr(pool)
    assert "secretpass" not in repr(pool)
    assert "proxy_configured=True" in repr(pool)

    # Create stale lock files + broken symlink
    profile = tmp_path / "profile"
    profile.mkdir(parents=True)
    (profile / "SingletonLock").symlink_to("nonexistent-host-99999")
    (profile / "SingletonSocket").write_text("stale", encoding="utf-8")
    (profile / "SingletonCookie").write_text("stale", encoding="utf-8")
    removed = cleanup_stale_singleton_locks(profile)
    assert len(removed) == 3
    assert not (profile / "SingletonLock").is_symlink()


async def test_browser_pool_stealth_launch_version_match_and_headed_fallback(tmp_path: Path) -> None:
    launches: list[dict[str, Any]] = []
    init_scripts: list[str] = []
    created_pages: list[Any] = []
    closed_contexts: int = 0

    class _MockPage:
        def __init__(self) -> None:
            self.closed = False

        def is_closed(self) -> bool:
            return self.closed

        async def close(self) -> None:
            self.closed = True

    class _MockBrowser:
        def __init__(self, version: str) -> None:
            self.version = version

    class _MockContext:
        def __init__(self, version: str) -> None:
            self.browser = _MockBrowser(version)
            self.closed = False

        async def add_init_script(self, script: str) -> None:
            init_scripts.append(script)

        async def new_page(self) -> _MockPage:
            p = _MockPage()
            created_pages.append(p)
            return p

        async def cookies(self, urls=None):
            del urls
            return [{"name": "__cf_bm", "value": "v"}]

        async def close(self) -> None:
            nonlocal closed_contexts
            closed_contexts += 1
            self.closed = True

    class _MockChromium:
        async def launch_persistent_context(self, user_data_dir: str, **kwargs: Any) -> _MockContext:
            launches.append({"user_data_dir": user_data_dir, **kwargs})
            # Report version 160 so BrowserPool detects mismatch vs version_detector "158.0" and relaunches
            return _MockContext("160.0.123.4")

    class _MockPW:
        def __init__(self) -> None:
            self.chromium = _MockChromium()
            self.stopped = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self.stopped = True

    pw_instance = _MockPW()
    pool = BrowserPool(
        tmp_path / "profile",
        headless=True,
        headed_fallback=True,
        proxy_url="http://127.0.0.1:8888",
        playwright_factory=lambda: pw_instance,
        version_detector=lambda: "158.0.8127.37",
    )

    async with pool:
        assert pool.is_started
        assert pool.user_agent == build_chrome_user_agent("160")
        assert len(launches) == 2
        assert closed_contexts == 1
        assert launches[1]["channel"] == "chrome"
        assert "--headless=new" in launches[1]["args"]
        assert "--disable-blink-features=AutomationControlled" in launches[1]["args"]
        assert launches[1]["proxy"] == {"server": "http://127.0.0.1:8888"}
        assert "navigator" in init_scripts[-1] and "webdriver" in init_scripts[-1]

        async with pool.acquire_page() as page:
            assert not page.is_closed()
        assert created_pages[0].is_closed()

        cookies = await pool.get_cookies()
        assert cookies == [{"name": "__cf_bm", "value": "v"}]

        escalated = await pool.escalate_to_headed()
        assert escalated is True
        assert pool.is_headless is False
        assert "--headless=new" not in launches[-1]["args"]
        assert launches[-1]["headless"] is False

    assert not pool.is_started
    assert pw_instance.stopped is True


async def test_browser_pool_acquire_page_closes_on_exception(tmp_path: Path) -> None:
    closed_flags: list[bool] = []

    class _ErrPage:
        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            closed_flags.append(True)

    class _Ctx:
        browser = type("B", (), {"version": "158.0.0.0"})()

        async def add_init_script(self, script: str) -> None:
            del script

        async def new_page(self):
            return _ErrPage()

        async def close(self) -> None:
            return None

    class _PW:
        chromium = type(
            "C",
            (),
            {"launch_persistent_context": staticmethod(lambda *a, **kw: asyncio.sleep(0, result=_Ctx()))},
        )()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    pool = BrowserPool(
        tmp_path / "prof",
        playwright_factory=lambda: _PW(),
        version_detector=lambda: "158.0.0.0",
    )
    with pytest.raises(RuntimeError, match="boom"):
        async with pool.acquire_page():
            raise RuntimeError("boom")
    assert closed_flags == [True]
    await pool.close()


def test_ensure_local_playwright_node_stages_cloudstorage_copy(tmp_path: Path) -> None:
    fake_cloud_dir = tmp_path / "CloudStorage" / "GoogleDrive" / ".venv" / "driver"
    fake_cloud_dir.mkdir(parents=True)
    fake_node = fake_cloud_dir / "node"
    fake_node.write_bytes(b"#!/bin/sh\necho v24.15.0\n")
    fake_node.chmod(0o755)

    cache_dir = tmp_path / "local_cache"
    staged = ensure_local_playwright_node(driver_node=fake_node, cache_dir=cache_dir)
    assert staged is not None
    assert staged.is_file()
    assert staged.read_bytes() == fake_node.read_bytes()
    assert (staged.stat().st_mode & 0o111) != 0


# ---------------------------------------------------------------------------
# Group 3 — RateGovernor
# ---------------------------------------------------------------------------


async def test_rate_governor_caps_concurrency_at_3_and_enforces_jitter() -> None:
    sleeps: list[float] = []

    async def fake_sleep(dur: float) -> None:
        sleeps.append(dur)
        await asyncio.sleep(0)

    governor = RateGovernor(
        max_concurrency=10,  # must be hard-capped to 3
        min_jitter_s=2.5,
        max_jitter_s=6.0,
        sleep_fn=fake_sleep,
        rng=random.Random(42),
    )
    sig = inspect.signature(governor.execute)
    assert "is_seat_fetch" in sig.parameters
    assert governor.max_concurrency == 3

    in_flight = 0
    max_observed = 0

    async def work(idx: int) -> int:
        nonlocal in_flight, max_observed
        in_flight += 1
        max_observed = max(max_observed, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return idx

    results = await asyncio.gather(
        *(governor.execute("amc-lincoln-square-13", lambda i=i: work(i)) for i in range(9))
    )
    assert results == list(range(9))
    assert max_observed <= 3
    assert len(sleeps) == 9
    assert all(2.5 <= s <= 6.0 for s in sleeps)


async def test_rate_governor_exponential_backoff_retry_after_and_non_retryable() -> None:
    sleeps: list[float] = []

    async def fake_sleep(dur: float) -> None:
        sleeps.append(dur)

    governor = RateGovernor(
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        max_retries=3,
        base_backoff_s=2.0,
        max_backoff_s=30.0,
        circuit_breaker_threshold=5,
        sleep_fn=fake_sleep,
        rng=lambda a, b: a,
    )

    attempts = 0

    async def flaky_429() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise WAFChallengeError("rate limited", status_code=429, retry_after=7.0)
        if attempts == 2:
            req = httpx.Request("GET", "https://www.amctheatres.com/test")
            resp = httpx.Response(503, request=req)
            raise httpx.HTTPStatusError("503", request=req, response=resp)
        return "ok"

    assert await governor.execute("amc-orpheum-7", flaky_429) == "ok"
    assert attempts == 3
    assert sleeps[0] == 7.0  # Retry-After honored
    assert sleeps[1] == 4.0  # 2.0 * 2**1

    # Non-retryable ValueError must fail immediately without backoff or breaker increment
    async def bad_value() -> str:
        raise ValueError("deterministic bug")

    with pytest.raises(ValueError, match="deterministic bug"):
        await governor.execute("amc-orpheum-7", bad_value)
    assert len(sleeps) == 2


async def test_rate_governor_circuit_breaker_isolation_cooldown_and_cap() -> None:
    now = 100.0
    sleeps: list[float] = []

    async def fake_sleep(dur: float) -> None:
        sleeps.append(dur)

    governor = RateGovernor(
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        max_retries=5,
        base_backoff_s=1.0,
        circuit_breaker_threshold=3,
        circuit_breaker_cooldown_s=60.0,
        max_seat_fetches=2,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now,
    )

    async def always_waf() -> str:
        raise WAFChallengeError("blocked", status_code=403, theater_slug="amc-empire-25")

    with pytest.raises(WAFChallengeError):
        await governor.execute("amc-empire-25", always_waf)

    assert governor.is_circuit_open("amc-empire-25") is True
    assert governor.is_circuit_open("amc-lincoln-square-13") is False

    with pytest.raises(CircuitBreakerOpenError):
        await governor.execute("amc-empire-25", lambda: asyncio.sleep(0, result="nope"))

    # Healthy theater still succeeds
    assert await governor.execute("amc-lincoln-square-13", lambda: asyncio.sleep(0, result="ok")) == "ok"

    # Cooldown elapsed -> half-open probe succeeds and resets breaker
    now += 61.0
    assert governor.is_circuit_open("amc-empire-25") is False
    assert await governor.execute("amc-empire-25", lambda: asyncio.sleep(0, result="recovered")) == "recovered"
    assert governor.is_circuit_open("amc-empire-25") is False

    # Seat fetch cap enforcement + reserved=True non-double-counting
    assert governor.try_reserve_seat_fetch() is True
    await governor.execute("amc-empire-25", lambda: asyncio.sleep(0, result="1"), is_seat_fetch=True, reserved=True)
    assert governor.seat_fetches_used == 1
    await governor.execute("amc-empire-25", lambda: asyncio.sleep(0, result="2"), is_seat_fetch=True)
    assert governor.seat_fetches_used == 2
    assert governor.try_reserve_seat_fetch() is False
    with pytest.raises(SeatFetchCapExceededError):
        await governor.execute("amc-empire-25", lambda: asyncio.sleep(0, result="3"), is_seat_fetch=True)


async def test_m1_playwright_showtime_provider_with_real_browser_pool_and_governor(
    tmp_path: Path,
) -> None:
    from datetime import date

    flight = '1:{"showtimeId":"9001","showDateTimeUtc":"2026-12-02T23:30:00Z","movie":{"name":"Dune","slug":"dune-1234"}}'
    ok_html = _next_f_html(flight)
    calls = 0

    class _ProviderPage:
        async def goto(self, url: str, **kwargs: Any):
            del url, kwargs
            nonlocal calls
            calls += 1
            if calls == 1:
                return _FakeResponse("https://www.amctheatres.com", status=403, body="Blocked")
            return _FakeResponse("https://www.amctheatres.com", status=200, body=ok_html)

        async def content(self) -> str:
            return "Blocked" if calls == 1 else ok_html

        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            return None

    class _Ctx:
        browser = type("B", (), {"version": "158.0.0.0"})()

        async def add_init_script(self, script: str) -> None:
            del script

        async def new_page(self):
            return _ProviderPage()

        async def close(self) -> None:
            return None

    class _PW:
        chromium = type(
            "C",
            (),
            {"launch_persistent_context": staticmethod(lambda *a, **kw: asyncio.sleep(0, result=_Ctx()))},
        )()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    pool = BrowserPool(
        tmp_path / "prof",
        playwright_factory=lambda: _PW(),
        version_detector=lambda: "158.0.0.0",
    )
    governor = RateGovernor(
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        base_backoff_s=0.1,
        sleep_fn=lambda d: asyncio.sleep(0),
    )
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    provider = PlaywrightShowtimeProvider(browser_pool=pool, rate_governor=governor)
    async with pool:
        candidates = await provider.fetch_theater_showtimes(lincoln, date(2026, 12, 2))
    assert calls == 2  # retried M1's WAFBlockedError automatically
    assert len(candidates) == 1
    assert candidates[0].showtime_id == "9001"



# ---------------------------------------------------------------------------
# Group 4 — xhr_interceptor.py
# ---------------------------------------------------------------------------


async def test_xhr_interceptor_html_rsc_with_refs_undefined_and_attrs(tmp_path: Path) -> None:
    guard = SchemaGuard(dead_letter_dir=tmp_path)
    flight = "\n".join(
        [
            '2:{"edges":[{"node":{"code":"imaxwithlaseratamc"}}]}',
            '3:{"name":"AMC Lincoln Square 13","slug":"$undefined"}',
            (
                '1:{"showtime":{"attributes":"$2",'
                '"showtimeHeaderInfoAttributes":{"edges":[{"node":{"name":"Reserved Seating"}}]},'
                '"movie":{"runTimeAttributes":["dolby3d","4dx"]},'
                '"theatre":"$3","auditorium":"$undefined",'
                '"display":{"auditoriumName":"IMAX 13"},'
                f'"seatingLayout":{json.dumps({**_sample_layout(base=1), "error": "$undefined"})}'
                "}}"
            ),
        ]
    )
    html = _next_f_html(flight)
    url = "https://www.amctheatres.com/showtimes/148392685/seats"
    page = _FakePage(responses=[_FakeResponse(url, headers={"content-type": "text/html"}, body=html)], html=html)

    req = SeatFetchRequest(showtime_id="148392685", theater_slug="amc-lincoln-square-13")
    res = await xi_mod.fetch_seat_map_from_page(page, req, guard)

    assert page.goto_calls == [url]
    assert page.listener_events == ["on:response", "remove:response"]
    assert res.ok and res.source == "rsc"
    assert res.payload is not None
    assert res.payload.auditorium is None
    assert res.payload.attributes == ["imaxwithlaseratamc", "Reserved Seating"]
    assert "dolby3d" not in res.payload.attributes
    assert res.display == {"auditoriumName": "IMAX 13"}


async def test_xhr_interceptor_rsc_flight_stream_and_xhr_precedence(tmp_path: Path) -> None:
    guard = SchemaGuard(dead_letter_dir=tmp_path)
    req = SeatFetchRequest(showtime_id="555001", theater_slug="amc-orpheum-7")
    url = "https://www.amctheatres.com/showtimes/555001/seats"

    # ?_rsc= flight stream without self.__next_f.push
    flight_stream = f'1:{json.dumps({"showtime": {"seatingLayout": _sample_layout(base=1)}})}'
    page_rsc = _FakePage(
        responses=[
            _FakeResponse(
                f"{url}?_rsc=abc123",
                headers={"content-type": "text/x-component"},
                body=flight_stream,
                delay_s=0.01,
            )
        ],
        html="<html><body></body></html>",
    )
    res_rsc = await xi_mod.fetch_seat_map_from_page(page_rsc, req, guard)
    assert res_rsc.ok and res_rsc.source == "rsc"

    # JSON XHR takes precedence over HTML RSC and waits for async response handler
    xhr_body = json.dumps({"seatingLayout": _sample_layout(base=0)})
    html_body = _next_f_html(f'1:{json.dumps({"showtime": {"seatingLayout": _sample_layout(base=1)}})}')
    page_xhr = _FakePage(
        responses=[
            _FakeResponse(url, headers={"content-type": "text/html"}, body=html_body),
            _FakeResponse(
                "https://www.amctheatres.com/api/showtimes/555001/seats",
                headers={"content-type": "application/json"},
                body=xhr_body,
                delay_s=0.01,
            ),
        ],
        html=html_body,
    )
    res_xhr = await xi_mod.fetch_seat_map_from_page(page_xhr, req, guard)
    assert res_xhr.ok and res_xhr.source == "xhr"
    assert res_xhr.payload.seats[0].row == 0


async def test_xhr_interceptor_waf_and_third_party_ignore(tmp_path: Path) -> None:
    assert issubclass(WAFChallengeError, WAFBlockedError)
    assert xi_mod.WAFChallengeError is rg_mod.WAFChallengeError

    guard = SchemaGuard(dead_letter_dir=tmp_path)
    req = SeatFetchRequest(showtime_id="777001", theater_slug="amc-empire-25")
    url = "https://www.amctheatres.com/showtimes/777001/seats"

    for status, body in [
        (403, "Attention Required! | Cloudflare"),
        (429, "Too Many Requests"),
        (500, "Internal Server Error"),
        (200, "<html><body><h1>ERROR 500</h1><p>Outtakes</p></body></html>"),
        (200, "<html><body><div>Just a moment...</div><script>window.cf_chl_opt={}</script></body></html>"),
        (200, "<html><body><a href='https://queue.amctheatres.com/wait'>Waiting room</a></body></html>"),
    ]:
        page = _FakePage(responses=[_FakeResponse(url, status=status, body=body)], html=body, goto_status=status)
        with pytest.raises(WAFChallengeError):
            await xi_mod.fetch_seat_map_from_page(page, req, guard)

    # Third-party 403 must be ignored if AMC page returns valid RSC seat map
    html_ok = _next_f_html(f'1:{json.dumps({"showtime": {"seatingLayout": _sample_layout(base=1)}})}')
    page_mixed = _FakePage(
        responses=[
            _FakeResponse("https://googleads.g.doubleclick.net/pagead", status=403, body="Forbidden"),
            _FakeResponse("https://gtm.amctheatres.com/gtm.js", status=403, body="Blocked"),
            _FakeResponse(url, status=200, headers={"content-type": "text/html"}, body=html_ok),
        ],
        html=html_ok,
    )
    res_ok = await xi_mod.fetch_seat_map_from_page(page_mixed, req, guard)
    assert res_ok.ok


async def test_xhr_interceptor_dom_fallback_and_malformed_rsc_no_fallback(tmp_path: Path) -> None:
    guard = SchemaGuard(dead_letter_dir=tmp_path)
    req = SeatFetchRequest(showtime_id="888001", theater_slug="amc-84th-street-6")
    url = "https://www.amctheatres.com/showtimes/888001/seats"

    dom_html = """
    <html><body>
      <div role="grid" aria-label="Seat Selection Map" style="grid-template-columns:repeat(4, 70px)">
        <div role="row">
          <div role="gridcell"><label class="cursor-pointer"><input name="A1" aria-label="Seat A1" type="checkbox"><svg><path fill="#DFC66B"></path></svg></label></div>
          <div></div>
          <div role="gridcell"><label class="cursor-not-allowed"><input name="A2" aria-label="Seat A2" type="checkbox" disabled><svg><path fill="#4D4337"></path></svg></label></div>
          <div role="gridcell"><label class="cursor-pointer"><input name="A3" aria-label="Wheelchair Seat A3" type="checkbox"><svg><path fill="#DFC66B"></path></svg></label></div>
        </div>
        <div role="row">
          <div role="gridcell"><label class="cursor-pointer"><input name="B1" aria-label="Companion Seat B1" type="checkbox"><svg><path fill="#DFC66B"></path></svg></label></div>
          <div role="gridcell"><label class="cursor-pointer"><input name="B2" aria-label="Love Seat B2" type="checkbox"><svg><path fill="#DFC66B"></path></svg></label></div>
          <div role="gridcell"><label class="cursor-pointer"><input name="B3" aria-label="Love Seat B3" type="checkbox"><svg><path fill="#DFC66B"></path></svg></label></div>
        </div>
      </div>
    </body></html>
    """
    page_dom = _FakePage(responses=[_FakeResponse(url, status=200, body=dom_html)], html=dom_html)
    res_dom = await xi_mod.fetch_seat_map_from_page(page_dom, req, guard)
    assert res_dom.ok and res_dom.source == "dom_fallback"
    assert res_dom.payload.rows == 2 and res_dom.payload.columns == 4
    types_by_pos = {(s.row, s.column): (s.type, s.available) for s in res_dom.payload.seats}
    assert types_by_pos[(1, 1)] == ("CanReserve", True)
    assert types_by_pos[(1, 2)] == ("NotASeat", False)
    assert types_by_pos[(1, 3)] == ("CanReserve", False)
    assert types_by_pos[(1, 4)] == ("Wheelchair", True)
    assert types_by_pos[(2, 1)] == ("Companion", True)
    assert types_by_pos[(2, 2)] == ("LoveSeatLeft", True)
    assert types_by_pos[(2, 3)] == ("LoveSeatRight", True)
    assert types_by_pos[(2, 4)] == ("NotASeat", False)

    # Malformed RSC seatingLayout MUST NOT fall back to DOM; must raise SchemaDriftError
    malformed_rsc = _next_f_html('1:{"showtime":{"seatingLayout":{"rows":0,"columns":4,"seats":[]}}}')
    combined_html = malformed_rsc.replace("</body>", dom_html + "</body>")
    page_bad_rsc = _FakePage(responses=[_FakeResponse(url, status=200, body=combined_html)], html=combined_html)
    with pytest.raises(SchemaDriftError):
        await xi_mod.fetch_seat_map_from_page(page_bad_rsc, req, guard)

    # Page with neither seat layout nor WAF raises SeatMapExtractionError (with dead-letter)
    empty_html = "<html><body><div>No seat map</div></body></html>"
    page_empty = _FakePage(responses=[_FakeResponse(url, status=200, body=empty_html)], html=empty_html)
    with pytest.raises(SeatMapExtractionError):
        await xi_mod.fetch_seat_map_from_page(page_empty, req, guard)


async def test_stream_seat_maps_incremental_cancellation_and_cap(tmp_path: Path) -> None:
    guard = SchemaGuard(dead_letter_dir=tmp_path)

    def make_page_factory():
        class _DynamicPage(_FakePage):
            async def goto(self, url: str, **kwargs: Any):
                sid = url.rstrip("/").split("/")[-2]
                if sid == "slow-1":
                    await asyncio.sleep(0.05)
                elif sid == "bad-2":
                    self._html = _next_f_html('1:{"showtime":{"seatingLayout":{"rows":0,"columns":1,"seats":[]}}}')
                    self._responses = [_FakeResponse(url, headers={"content-type": "text/html"}, body=self._html)]
                    return await super().goto(url, **kwargs)
                html = _next_f_html(f'1:{json.dumps({"showtime": {"seatingLayout": _sample_layout(base=1)}})}')
                self._html = html
                self._responses = [_FakeResponse(url, headers={"content-type": "text/html"}, body=html)]
                return await super().goto(url, **kwargs)

        return _DynamicPage()

    pool = _RoutingPool(make_page_factory)
    governor = RateGovernor(
        max_concurrency=3,
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        max_seat_fetches=3,
        sleep_fn=lambda d: asyncio.sleep(0),
    )

    reqs = [
        SeatFetchRequest(showtime_id="slow-1", theater_slug="amc-lincoln-square-13"),
        SeatFetchRequest(showtime_id="fast-2", theater_slug="amc-orpheum-7"),
        SeatFetchRequest(showtime_id="bad-2", theater_slug="amc-84th-street-6"),
        SeatFetchRequest(showtime_id="extra-4", theater_slug="amc-village-7"),
    ]

    results: list[SeatMapResult] = []
    async for res in stream_seat_maps(reqs, pool, governor=governor, guard=guard, max_concurrency=3):
        results.append(res)

    assert len(results) == 3  # capped at max_seat_fetches=3
    assert results[0].showtime_id == "fast-2"  # yielded out-of-order before slow-1
    by_id = {r.showtime_id: r for r in results}
    assert by_id["fast-2"].ok
    assert by_id["slow-1"].ok
    assert isinstance(by_id["bad-2"].error, SchemaDriftError)

    # Early consumer break cancels background workers cleanly with zero pending tasks
    gov2 = RateGovernor(min_jitter_s=0.0, max_jitter_s=0.0, sleep_fn=lambda d: asyncio.sleep(0))
    payloads: list[SeatMapPayload] = []
    async with contextlib.aclosing(
        iter_seat_map_payloads(["s1", "s2", "s3"], pool, governor=gov2, guard=guard)
    ) as stream:
        async for payload in stream:
            payloads.append(payload)
            break
    assert len(payloads) == 1
    current = asyncio.current_task()
    leaked = [
        t for t in asyncio.all_tasks() if t is not current and not t.done()
    ]
    assert leaked == []


# ---------------------------------------------------------------------------
# Group 5 — Live NYC Room Fixtures Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,expected_slug,required_types",
    [
        ("lincoln_square_imax.json", "amc-lincoln-square-13", {"CanReserve", "NotASeat"}),
        ("dolby_split_level.json", "amc-lincoln-square-13", {"CanReserve", "LoveSeatLeft", "LoveSeatRight", "NotASeat"}),
        ("standard_stadium_laser.json", "amc-orpheum-7", {"CanReserve", "NotASeat"}),
        ("small_recliner.json", "amc-84th-street-6", {"CanReserve", "NotASeat"}),
    ],
)
def test_live_nyc_room_fixtures_valid_and_anonymized(
    tmp_path: Path,
    filename: str,
    expected_slug: str,
    required_types: set[str],
) -> None:
    fixture_path = FIXTURES_DIR / filename
    assert fixture_path.is_file(), f"Missing fixture {fixture_path}"

    raw_text = fixture_path.read_text(encoding="utf-8")
    lowered = raw_text.lower()
    for forbidden in (
        "queueittoken",
        "__cf_bm",
        "queueitaccepted",
        "set-cookie",
        "x-amc-vendor-key",
        "doubleclick.net",
        "googleadservices",
        "adsrvr.org",
        "cf-ray",
    ):
        assert forbidden not in lowered, f"Forbidden token/URL {forbidden!r} found in {filename}"

    raw_data = json.loads(raw_text)
    payload = validate_seat_map(raw_data, raw_data["showtime_id"], dead_letter_dir=tmp_path)
    assert payload.theatre_slug == expected_slug
    assert payload.source == "fixture"
    assert payload.rows >= 5 and payload.columns >= 5
    observed_types = {s.type for s in payload.seats}
    assert required_types <= observed_types

    if filename == "dolby_split_level.json":
        by_row: dict[int, list[Any]] = {}
        for seat in payload.seats:
            by_row.setdefault(seat.row, []).append(seat)
        gap_rows = [r for r, rs in by_row.items() if all(x.type == "NotASeat" for x in rs)]
        assert len(gap_rows) >= 1, "Expected split-level all-NotASeat gap rows in Dolby fixture"


# ---------------------------------------------------------------------------
# Group 6 — Additional Edge Cases (Cancellation, Timeout, Circuit Skip, Escalation)
# ---------------------------------------------------------------------------


async def test_browser_pool_escalation_disabled_and_already_headed(tmp_path: Path) -> None:
    pool_no_fb = BrowserPool(tmp_path / "p1", headless=True, headed_fallback=False)
    assert await pool_no_fb.escalate_to_headed() is False

    pool_headed = BrowserPool(tmp_path / "p2", headless=False, headed_fallback=True)
    assert await pool_headed.escalate_to_headed() is False


async def test_rate_governor_timeout_toggle_reset_and_on_challenge() -> None:
    events: list[tuple[str, int]] = []
    gov = RateGovernor(
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        max_retries=2,
        base_backoff_s=0.0,
        circuit_breaker_threshold=2,
        retry_on_timeout=False,
        sleep_fn=lambda d: asyncio.sleep(0),
        on_challenge=lambda slug, exc, n: events.append((slug, n)),
    )
    with pytest.raises(TimeoutError):
        await gov.execute("amc-kips-bay-15", lambda: _raise_timeout())
    assert events == []  # retry_on_timeout=False did not trip challenge hook

    gov2 = RateGovernor(
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        max_retries=2,
        base_backoff_s=0.0,
        circuit_breaker_threshold=2,
        retry_on_timeout=True,
        sleep_fn=lambda d: asyncio.sleep(0),
        on_challenge=lambda slug, exc, n: events.append((slug, n)),
    )
    with pytest.raises(TimeoutError):
        await gov2.execute("amc-kips-bay-15", lambda: _raise_timeout())
    assert events == [("amc-kips-bay-15", 1), ("amc-kips-bay-15", 2)]
    assert gov2.is_circuit_open("amc-kips-bay-15") is True
    gov2.reset_circuit("amc-kips-bay-15")
    assert gov2.is_circuit_open("amc-kips-bay-15") is False


async def _raise_timeout() -> None:
    raise TimeoutError("navigation timeout")


async def test_xhr_interceptor_goto_error_cleans_listener_and_circuit_skip(tmp_path: Path) -> None:
    guard = SchemaGuard(dead_letter_dir=tmp_path)
    err_page = _FakePage(goto_error=TimeoutError("timed out"))
    req = SeatFetchRequest(showtime_id="999001", theater_slug="amc-village-7")
    with pytest.raises(TimeoutError):
        await xi_mod.fetch_seat_map_from_page(err_page, req, guard)
    assert err_page.listener_events == ["on:response", "remove:response"]

    # Circuit-open theater must be skipped without burning seat-fetch budget
    governor = RateGovernor(
        min_jitter_s=0.0,
        max_jitter_s=0.0,
        circuit_breaker_threshold=1,
        max_seat_fetches=1,
        sleep_fn=lambda d: asyncio.sleep(0),
    )
    with pytest.raises(WAFChallengeError):
        await governor.execute(
            "amc-empire-25",
            lambda: _raise_waf("amc-empire-25"),
        )
    assert governor.is_circuit_open("amc-empire-25") is True

    ok_html = _next_f_html(f'1:{json.dumps({"showtime": {"seatingLayout": _sample_layout(base=1)}})}')
    pool = _RoutingPool(
        lambda: _FakePage(
            responses=[
                _FakeResponse(
                    "https://www.amctheatres.com/showtimes/good-1/seats",
                    headers={"content-type": "text/html"},
                    body=ok_html,
                )
            ],
            html=ok_html,
        )
    )
    results = [
        res
        async for res in stream_seat_maps(
            [
                SeatFetchRequest(showtime_id="blocked-1", theater_slug="amc-empire-25"),
                SeatFetchRequest(showtime_id="good-1", theater_slug="amc-village-7"),
            ],
            pool,
            governor=governor,
            guard=guard,
        )
    ]
    assert len(results) == 1
    assert results[0].showtime_id == "good-1" and results[0].ok
    assert governor.seat_fetches_used == 1


async def _raise_waf(slug: str) -> None:
    raise WAFChallengeError("blocked", status_code=403, theater_slug=slug)


async def test_xhr_interceptor_ignores_blob_and_non_http_urls(tmp_path: Path) -> None:
    assert xi_mod._is_amc_target_url("blob:https://www.amctheatres.com/1234-5678") is False
    assert xi_mod._is_amc_target_url("data:text/plain;base64,SGVsbG8=") is False
    assert xi_mod._is_amc_target_url("https://www.amctheatres.com/showtimes/123/seats") is True

    class _HangingBlobResponse(_FakeResponse):
        async def text(self) -> str:
            await asyncio.sleep(60.0)
            return ""

    guard = SchemaGuard(dead_letter_dir=tmp_path)
    ok_html = _next_f_html(f'1:{json.dumps({"showtime": {"seatingLayout": _sample_layout(base=1)}})}')
    page = _FakePage(
        responses=[
            _HangingBlobResponse("blob:https://www.amctheatres.com/abc", body=""),
            _FakeResponse(
                "https://www.amctheatres.com/showtimes/777111/seats",
                headers={"content-type": "text/html"},
                body=ok_html,
            ),
        ],
        html=ok_html,
    )
    req = SeatFetchRequest(showtime_id="777111", theater_slug="amc-lincoln-square-13")
    res = await asyncio.wait_for(xi_mod.fetch_seat_map_from_page(page, req, guard), timeout=2.0)
    assert res.ok and res.payload is not None and res.payload.showtime_id == "777111"


async def test_browser_pool_recovers_from_driver_disconnect_and_skips_dead_close(tmp_path: Path) -> None:
    assert bp_mod.is_driver_disconnect_error(
        Exception("Connection closed while reading from the driver")
    )
    assert bp_mod.is_driver_disconnect_error(BrokenPipeError("pipe closed by peer"))

    # CloudStorage relocation check
    local_normal = bp_mod.ensure_local_profile_dir(tmp_path / "profile", cache_dir=tmp_path / "cache_p")
    assert local_normal == (tmp_path / "profile").resolve()
    cloud_target = Path("/tmp/Library/CloudStorage/GoogleDrive-x/My Drive/app/data/browser_profile")
    relocated = bp_mod.ensure_local_profile_dir(cloud_target, cache_dir=tmp_path / "staged_profile")
    assert relocated == tmp_path / "staged_profile"
    assert relocated.is_dir()

    launches = 0
    dead_page_close_calls = 0

    class _DeadFirstPage:
        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            nonlocal dead_page_close_calls
            dead_page_close_calls += 1

    class _HealthyPage:
        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            pass

    class _MockContext:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.browser = type("_B", (), {"version": "160.0.0.0"})()

        async def add_init_script(self, script: str) -> None:
            del script

        async def new_page(self) -> Any:
            if self.idx == 1:
                raise Exception("Connection closed while reading from the driver")
            return _HealthyPage()

        async def close(self) -> None:
            pass

    class _MockChromium:
        async def launch_persistent_context(self, user_data_dir: str, **kwargs: Any) -> Any:
            nonlocal launches
            del user_data_dir, kwargs
            launches += 1
            return _MockContext(launches)

    class _MockPW:
        def __init__(self) -> None:
            self.chromium = _MockChromium()
            self._killed = False

        async def __aenter__(self) -> _MockPW:
            return self

        async def __aexit__(self, *args: Any) -> None:
            del args

    pool = BrowserPool(
        tmp_path / "profile",
        headless=True,
        playwright_factory=_MockPW,
        version_detector=lambda: "160.0.0.0",
    )

    async with pool:
        async with pool.acquire_page() as page:
            assert isinstance(page, _HealthyPage)
    assert launches == 2
    assert dead_page_close_calls == 0


async def test_stream_seat_maps_aborts_cleanly_on_repeated_driver_disconnects(tmp_path: Path) -> None:
    guard = SchemaGuard(dead_letter_dir=tmp_path)
    acquire_attempts = 0

    class _DyingPool:
        @contextlib.asynccontextmanager
        async def acquire_page(self):
            nonlocal acquire_attempts
            acquire_attempts += 1
            raise Exception("Connection closed while reading from the driver")
            yield  # pragma: no cover

    requests = [SeatFetchRequest(showtime_id=f"st-{i}", theater_slug="amc-empire-25") for i in range(30)]
    results = [
        res
        async for res in stream_seat_maps(
            requests,
            _DyingPool(),
            guard=guard,
            max_concurrency=3,
        )
    ]
    assert acquire_attempts <= 5
    assert len(results) == acquire_attempts
    assert all(not r.ok and r.error is not None for r in results)

