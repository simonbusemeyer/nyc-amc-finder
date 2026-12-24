"""Offline integration and unit tests for M4 CacheStore and 3-stage Orchestrator funnel."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.app import (
    SEATMAPS_TTL_SECONDS,
    SHOWTIMES_TTL_SECONDS,
    SNAPSHOTS_TTL_SECONDS,
    CacheStore,
    Orchestrator,
    rescore_from_snapshot,
)
from src.config import Settings
from src.discovery.registry import load_registry
from src.discovery.showtime_fetcher import ShowtimeFetchError, WAFBlockedError
from src.ingestion.rate_governor import CircuitBreakerOpenError, RateGovernor, WAFChallengeError
from src.ingestion.schema_guard import SchemaDriftError
from src.models.schemas import (
    NY_TZ,
    FormatEnum,
    NYCRegistry,
    QuerySnapshot,
    ScoredShowtime,
    SearchProgressEvent,
    SeatMapPayload,
    SeatingEnum,
    ShowtimeCandidate,
    ShowtimeQuery,
    TheaterCapability,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    real_socket = socket.socket

    def _deny_inet(*args: Any, **kwargs: Any) -> Any:
        family = kwargs.get("family", args[0] if args else socket.AF_INET)
        if family == socket.AF_UNIX:
            return real_socket(*args, **kwargs)
        raise AssertionError("Network calls are strictly forbidden in offline M4 tests")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network calls are strictly forbidden in offline M4 tests")

    monkeypatch.setattr(socket, "socket", _deny_inet)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "request", _deny)


class FakeClock:
    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class RecordingShowtimeProvider:
    """In-memory ShowtimeProvider recording every call including movie_query."""

    def __init__(
        self,
        data: Mapping[tuple[str, date], Sequence[ShowtimeCandidate] | BaseException] | None = None,
        *,
        default: Sequence[ShowtimeCandidate] = (),
    ) -> None:
        self._data = dict(data or {})
        self._default = list(default)
        self.calls: list[tuple[str, date, str | None]] = []

    async def fetch_theater_showtimes(
        self,
        theater: TheaterCapability,
        date_ny: date,
        movie_query: str | None = None,
    ) -> list[ShowtimeCandidate]:
        self.calls.append((theater.slug, date_ny, movie_query))
        outcome = self._data.get((theater.slug, date_ny), self._default)
        if isinstance(outcome, BaseException):
            raise outcome
        return list(outcome)


@dataclass(slots=True)
class FakeSeatResult:
    """Deliberately omits `.ok` to verify duck-typing on `error` and `payload`."""

    showtime_id: str
    payload: SeatMapPayload | None = None
    source: str = "fixture"
    error: BaseException | None = None


class RecordingSeatMapFetcher:
    """In-memory seat-map streamer compatible with Orchestrator.seatmap_fetcher."""

    def __init__(
        self,
        outcomes: Mapping[str, SeatMapPayload | BaseException] | None = None,
        *,
        default_payload: SeatMapPayload | None = None,
    ) -> None:
        self._outcomes = dict(outcomes or {})
        self._default_payload = default_payload
        self.fetched_ids: list[str] = []

    async def stream(
        self,
        requests: Sequence[Any],
        pool: Any = None,
        governor: Any = None,
        guard: Any = None,
    ) -> AsyncIterator[FakeSeatResult]:
        del pool, guard
        for req in requests:
            sid = str(getattr(req, "showtime_id"))
            slug = str(getattr(req, "theater_slug", "unknown"))
            if governor is not None:
                is_open = getattr(governor, "is_circuit_open", None)
                if callable(is_open) and is_open(slug):
                    continue
                reserve = getattr(governor, "try_reserve_seat_fetch", None)
                if callable(reserve) and not reserve():
                    break

            self.fetched_ids.append(sid)
            outcome = self._outcomes.get(sid, self._default_payload)
            if isinstance(outcome, BaseException):
                yield FakeSeatResult(showtime_id=sid, payload=None, error=outcome)
            else:
                yield FakeSeatResult(showtime_id=sid, payload=outcome, error=None)


def _load_fixture_payload(filename: str) -> SeatMapPayload:
    path = FIXTURES_DIR / filename
    if not path.exists():
        if os.getenv("AMC_REQUIRE_REAL_FIXTURES") == "1":
            pytest.fail(f"Required M2 fixture missing: {path}")
        pytest.skip(f"Fixture {filename} not present")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SeatMapPayload.model_validate(raw)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=REPO_ROOT,
        db_path=tmp_path / "cache" / "amc.db",
        dead_letter_dir=tmp_path / "dead_letter",
        browser_profile_dir=tmp_path / "browser_profile",
        registry_path=REPO_ROOT / "src" / "discovery" / "nyc_registry.json",
    )


def _make_candidate(
    *,
    showtime_id: str,
    theater_slug: str = "amc-lincoln-square-13",
    theater_name: str = "AMC Lincoln Square 13",
    borough: str = "Manhattan",
    movie_title: str = "Dune: Part Two",
    movie_slug: str = "dune-part-two",
    starts_at_utc: datetime | None = None,
    formats: Sequence[FormatEnum] = (FormatEnum.IMAX_LASER,),
    seating: Sequence[SeatingEnum] = (SeatingEnum.RESERVED,),
    is_sold_out: bool = False,
    auditorium: str | None = "IMAX 1",
) -> ShowtimeCandidate:
    utc_dt = starts_at_utc or datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    return ShowtimeCandidate(
        showtime_id=showtime_id,
        movie_title=movie_title,
        movie_slug=movie_slug,
        theater_slug=theater_slug,
        theater_name=theater_name,
        borough=borough,
        starts_at_utc=utc_dt,
        formats=list(formats),
        seating=list(seating),
        auditorium=auditorium,
        is_sold_out=is_sold_out,
    )


def _make_query(**overrides: Any) -> ShowtimeQuery:
    defaults: dict[str, Any] = {
        "movie_query": "Dune",
        "start_date": date(2026, 12, 1),
        "end_date": date(2026, 12, 1),
        "party_size": 2,
        "min_sightline_score": 75.0,
        "group_by": "rank",
        "max_seat_fetches": 40,
    }
    defaults.update(overrides)
    return ShowtimeQuery(**defaults)


@pytest.fixture(scope="module")
def registry() -> NYCRegistry:
    return load_registry()


# ---------------------------------------------------------------------------
# CacheStore Unit & Persistence Tests
# ---------------------------------------------------------------------------


def test_cache_store_pragmas_lifecycle_and_default_ttls(tmp_path: Path) -> None:
    assert SHOWTIMES_TTL_SECONDS == 1800.0
    assert SEATMAPS_TTL_SECONDS == 180.0
    assert SNAPSHOTS_TTL_SECONDS == 600.0

    db_path = tmp_path / "nested" / "sub" / "cache.db"
    clock = FakeClock()
    with CacheStore(db_path, clock_fn=clock) as store:
        assert db_path.exists()
        assert not (tmp_path / "nested" / "sub" / "cache.db-wal").exists()

        check_conn = sqlite3.connect(str(db_path))
        try:
            journal_mode = check_conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(journal_mode).lower() == "delete"
        finally:
            check_conn.close()

        # Verify internal connection pragmas directly
        assert str(store._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "delete"
        assert store._conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 5000
        assert store._conn.execute("PRAGMA synchronous;").fetchone()[0] == 1

    # Idempotent close & closed guard
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.get_showtimes("amc-lincoln-square-13", date(2026, 12, 1))


def test_cache_store_showtimes_empty_list_and_exact_ttl_boundary(tmp_path: Path) -> None:
    clock = FakeClock(1000.0)
    with CacheStore(tmp_path / "cache.db", clock_fn=clock) as store:
        d = date(2026, 12, 1)
        assert store.get_showtimes("amc-lincoln-square-13", d) is None

        # Empty cached list MUST return [] (cache hit), not None
        store.set_showtimes("amc-orpheum-7", d, [])
        empty_hit = store.get_showtimes("amc-orpheum-7", d)
        assert empty_hit == []

        cand = _make_candidate(showtime_id="st-tz-1")
        store.set_showtimes("amc-lincoln-square-13", d, [cand])

        clock.advance(1799.0)
        hit = store.get_showtimes("amc-lincoln-square-13", d)
        assert hit is not None and len(hit) == 1
        assert hit[0].starts_at_nyc.tzinfo == NY_TZ

        # fresh=True bypasses without deleting
        assert store.get_showtimes("amc-lincoln-square-13", d, fresh=True) is None
        assert store.get_showtimes("amc-lincoln-square-13", d) is not None

        # Exact TTL boundary (1000 + 1800 = 2800): expires_at <= now -> expired
        clock.advance(1.0)
        assert store.get_showtimes("amc-lincoln-square-13", d) is None


def test_cache_store_seatmaps_snapshots_short_hash_collisions_and_purge(tmp_path: Path) -> None:
    payload = _load_fixture_payload("dolby_split_level.json")
    clock = FakeClock(5000.0)

    with CacheStore(tmp_path / "cache.db", clock_fn=clock) as store:
        store.set_seatmap(payload.showtime_id, payload)
        clock.advance(179.0)
        assert store.get_seatmap(payload.showtime_id) == payload
        assert store.get_seatmap(payload.showtime_id, fresh=True) is None
        clock.advance(1.0)
        assert store.get_seatmap(payload.showtime_id) is None

        # Exact vs short_hash collision handling
        q1 = _make_query(movie_query="Dune")
        q2 = _make_query(movie_query="Wicked")
        shared_prefix = "deadbeefcafe"
        h1 = shared_prefix + "0" * 52
        h2 = shared_prefix + "1" * 52

        s1 = QuerySnapshot(
            query_hash=h1,
            query=q1,
            all_scored=[],
            funnel_stats={"stage1_theaters_remaining": 1},
            created_at=0.0,
            expires_at=0.0,
        )
        s2 = QuerySnapshot(
            query_hash=h2,
            query=q2,
            all_scored=[],
            funnel_stats={"stage1_theaters_remaining": 2},
            created_at=0.0,
            expires_at=0.0,
        )
        stored1 = store.set_snapshot(s1, ttl_seconds=60.0)
        assert stored1.created_at == 5180.0
        assert stored1.expires_at == 5240.0

        assert store.get_snapshot(h1) is not None
        assert store.get_snapshot(shared_prefix) is None  # exact lookup only
        assert store.get_snapshot_by_short_hash(shared_prefix) is not None

        store.set_snapshot(s2, ttl_seconds=600.0)
        # Ambiguous collision while both active -> None (or ValueError when requested)
        assert store.get_snapshot_by_short_hash(shared_prefix) is None
        with pytest.raises(ValueError, match="Ambiguous"):
            store.get_snapshot_by_short_hash(shared_prefix, raise_on_collision=True)

        # Once s1 expires, only s2 remains active so short_hash resolves cleanly
        clock.advance(60.0)
        resolved = store.get_snapshot_by_short_hash(shared_prefix)
        assert resolved is not None
        assert resolved.query_hash == h2

        # Corrupt JSON self-healing + purge_expired
        store._conn.execute(
            "INSERT OR REPLACE INTO seatmaps_cache VALUES (?, ?, ?, ?);",
            ("corrupt-id", "{not-valid-json", clock.now, clock.now + 100.0),
        )
        assert store.get_seatmap("corrupt-id") is None

        store.set_showtimes("amc-orpheum-7", date(2026, 12, 1), [])
        clock.advance(2000.0)
        purged = store.purge_expired()
        assert purged >= 2


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Funnel Behavior
# ---------------------------------------------------------------------------


async def test_stage1_and_stage2_any_match_vs_strict_all_imax_recliner(
    tmp_path: Path,
    registry: NYCRegistry,
) -> None:
    small_recliner = _load_fixture_payload("small_recliner.json")
    day = date(2026, 12, 1)
    # Showtime 1: IMAX_LASER + CLUB_ROCKER (matches ANY_MATCH, fails STRICT_ALL)
    st_imax_rocker = _make_candidate(
        showtime_id="st-imax-rocker",
        theater_slug="amc-lincoln-square-13",
        theater_name="AMC Lincoln Square 13",
        starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
    )
    # Showtime 2: DOLBY + RECLINER (matches ANY_MATCH, fails STRICT_ALL)
    st_dolby_recliner = _make_candidate(
        showtime_id="st-dolby-recliner",
        theater_slug="amc-lincoln-square-13",
        theater_name="AMC Lincoln Square 13",
        starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.DOLBY],
        seating=[SeatingEnum.RECLINER],
    )

    provider_any = RecordingShowtimeProvider(
        {("amc-lincoln-square-13", day): [st_imax_rocker, st_dolby_recliner]}
    )
    fetcher_any = RecordingSeatMapFetcher(default_payload=small_recliner)
    q_any = _make_query(
        start_date=day,
        end_date=day,
        formats=[FormatEnum.IMAX],
        seating=[SeatingEnum.RECLINER],
        filter_mode="ANY_MATCH",
        min_sightline_score=0.0,
    )
    async with Orchestrator(_make_settings(tmp_path / "any"), registry=registry, showtime_provider=provider_any, seatmap_fetcher=fetcher_any) as orch:
        final_any = await orch.search(q_any)

    # 10 active venues match IMAX or RECLINER (only amc-orpheum-7 lacks both)
    assert len(provider_any.calls) == 10
    assert all(mq is None for _, _, mq in provider_any.calls)
    assert len(fetcher_any.fetched_ids) == 2
    assert {r.showtime.showtime_id for r in final_any.results} == {
        "st-imax-rocker",
        "st-dolby-recliner",
    }

    provider_strict = RecordingShowtimeProvider(
        {("amc-lincoln-square-13", day): [st_imax_rocker, st_dolby_recliner]}
    )
    fetcher_strict = RecordingSeatMapFetcher(default_payload=small_recliner)
    q_strict = q_any.model_copy(update={"filter_mode": "STRICT_ALL"})
    async with Orchestrator(_make_settings(tmp_path / "strict"), registry=registry, showtime_provider=provider_strict, seatmap_fetcher=fetcher_strict) as orch:
        final_strict = await orch.search(q_strict)

    # Only 5 venues support both IMAX and RECLINER at venue level
    assert len(provider_strict.calls) == 5
    # Both showtimes fail STRICT_ALL at Stage 2 -> 0 Stage 3 fetches
    assert fetcher_strict.fetched_ids == []
    assert final_strict.results == []
    assert final_strict.diagnostic is not None
    assert final_strict.diagnostic.eliminated_at_stage == "stage2"
    assert final_strict.diagnostic.stage1_theaters_remaining == 5
    assert final_strict.diagnostic.stage2_showtimes_found == 2
    assert final_strict.diagnostic.stage2_after_filters == 0


async def test_stage1_zero_theaters_avoids_network_and_browser_pool(
    tmp_path: Path,
    registry: NYCRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_pool(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("BrowserPool must not be created on Stage 1 elimination")

    monkeypatch.setattr("src.app.orchestrator.BrowserPool.from_settings", _fail_pool)
    provider = RecordingShowtimeProvider()
    q = _make_query(boroughs=["Queens"])

    async with Orchestrator(_make_settings(tmp_path), registry=registry, showtime_provider=provider) as orch:
        events = [e async for e in orch.run_search(q)]

    assert [e.stage for e in events] == ["stage1", "complete"]
    assert provider.calls == []
    final = events[-1]
    assert final.is_final is True
    assert final.diagnostic is not None
    assert final.diagnostic.eliminated_at_stage == "stage1"
    assert final.diagnostic.stage1_theaters_remaining == 0


async def test_stage2_est_edt_midnight_boundaries_and_cross_movie_cache_reuse(
    tmp_path: Path,
    registry: NYCRegistry,
) -> None:
    recliner = _load_fixture_payload("small_recliner.json")
    # 2026-12-02T04:30:00Z -> 2026-12-01 23:30 EST (Dec 1 in NY)
    dec1_late_dune = _make_candidate(
        showtime_id="dec1-2330-est",
        theater_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        movie_title="Dune: Part Two",
        movie_slug="dune-part-two",
        starts_at_utc=datetime(2026, 12, 2, 4, 30, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    # 2026-12-02T05:05:00Z -> 2026-12-02 00:05 EST (Dec 2 in NY)
    dec2_early_dune = _make_candidate(
        showtime_id="dec2-0005-est",
        theater_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        movie_title="Dune: Part Two",
        movie_slug="dune-part-two",
        starts_at_utc=datetime(2026, 12, 2, 5, 5, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    # Unrelated movie on the same theater/date should remain in showtimes_cache!
    dec1_wicked = _make_candidate(
        showtime_id="dec1-wicked",
        theater_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        movie_title="Wicked",
        movie_slug="wicked",
        starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )

    provider = RecordingShowtimeProvider(
        {
            ("amc-84th-street-6", date(2026, 12, 1)): [dec1_late_dune, dec2_early_dune, dec1_wicked],
            ("amc-84th-street-6", date(2026, 12, 2)): [dec2_early_dune],
        }
    )
    fetcher = RecordingSeatMapFetcher(default_payload=recliner)
    settings = _make_settings(tmp_path)

    with CacheStore(settings.db_path) as cache:
        async with Orchestrator(
            settings,
            registry=registry,
            cache_store=cache,
            showtime_provider=provider,
            seatmap_fetcher=fetcher,
        ) as orch:
            q_dec1_dune = _make_query(
                movie_query="Dune",
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 1),
                theaters=["amc-84th-street-6"],
                min_sightline_score=0.0,
            )
            res_dec1 = await orch.search(q_dec1_dune)
            assert [r.showtime.showtime_id for r in res_dec1.results] == ["dec1-2330-est"]
            assert len(provider.calls) == 1
            assert provider.calls[0][2] is None  # movie_query=None avoids cache poisoning

            # Searching a DIFFERENT movie on cached (amc-84th-street-6, 2026-12-01) makes 0 provider calls!
            q_dec1_wicked = _make_query(
                movie_query="Wicked",
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 1),
                theaters=["amc-84th-street-6"],
                min_sightline_score=0.0,
            )
            res_wicked = await orch.search(q_dec1_wicked)
            assert [r.showtime.showtime_id for r in res_wicked.results] == ["dec1-wicked"]
            assert len(provider.calls) == 1

            # Searching a nonexistent movie yields stage2_showtimes_found == 0 (not counting Wicked/Dune)
            q_missing = _make_query(
                movie_query="Nonexistent Movie XYZ",
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 1),
                theaters=["amc-84th-street-6"],
            )
            res_missing = await orch.search(q_missing)
            assert res_missing.diagnostic is not None
            assert res_missing.diagnostic.eliminated_at_stage == "stage2"
            assert res_missing.diagnostic.stage2_showtimes_found == 0

            # Querying Dec 2 captures 05:05Z (00:05 EST) and excludes 04:30Z (23:30 EST Dec 1)
            q_dec2 = _make_query(
                movie_query="Dune",
                start_date=date(2026, 12, 2),
                end_date=date(2026, 12, 2),
                theaters=["amc-84th-street-6"],
                min_sightline_score=0.0,
            )
            res_dec2 = await orch.search(q_dec2)
            assert [r.showtime.showtime_id for r in res_dec2.results] == ["dec2-0005-est"]

            # Time-window exclusion produces stage2_showtimes_found > 0, stage2_after_filters == 0
            q_morning = _make_query(
                movie_query="Dune",
                start_date=date(2026, 12, 1),
                end_date=date(2026, 12, 1),
                theaters=["amc-84th-street-6"],
                time_window=(time(9, 0), time(12, 0)),
            )
            res_morning = await orch.search(q_morning)
            assert res_morning.diagnostic is not None
            assert res_morning.diagnostic.eliminated_at_stage == "stage2"
            assert res_morning.diagnostic.stage2_showtimes_found == 1
            assert res_morning.diagnostic.stage2_after_filters == 0

    # Summer EDT boundary check: 2026-07-02T03:30:00Z -> 2026-07-01 23:30 EDT
    edt_late = _make_candidate(
        showtime_id="july1-2330-edt",
        theater_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        starts_at_utc=datetime(2026, 7, 2, 3, 30, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    edt_provider = RecordingShowtimeProvider(
        {("amc-84th-street-6", date(2026, 7, 1)): [edt_late]}
    )
    async with Orchestrator(
        _make_settings(tmp_path / "edt"),
        registry=registry,
        showtime_provider=edt_provider,
        seatmap_fetcher=RecordingSeatMapFetcher(default_payload=recliner),
    ) as orch:
        res_edt = await orch.search(
            _make_query(
                movie_query="Dune",
                start_date=date(2026, 7, 1),
                end_date=date(2026, 7, 1),
                theaters=["amc-84th-street-6"],
                min_sightline_score=0.0,
            )
        )
        assert [r.showtime.showtime_id for r in res_edt.results] == ["july1-2330-edt"]


# ---------------------------------------------------------------------------
# Stage 3 Cap, Prioritization, Cache Isolation & Error Resilience
# ---------------------------------------------------------------------------


async def test_stage3_max_seat_fetches_prioritization_and_cache_hit_isolation(
    tmp_path: Path,
    registry: NYCRegistry,
) -> None:
    recliner = _load_fixture_payload("small_recliner.json")
    day = date(2026, 12, 1)

    cands = [
        _make_candidate(
            showtime_id="st-std-1",
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.STANDARD],
        ),
        _make_candidate(
            showtime_id="st-laser-2",
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 10, tzinfo=timezone.utc),
            formats=[FormatEnum.LASER],
        ),
        _make_candidate(
            showtime_id="st-dolby-3",
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 20, tzinfo=timezone.utc),
            formats=[FormatEnum.DOLBY],
        ),
        _make_candidate(
            showtime_id="st-imax70-4",
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 30, tzinfo=timezone.utc),
            formats=[FormatEnum.IMAX_70MM],
        ),
        _make_candidate(
            showtime_id="st-imax-5",
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 40, tzinfo=timezone.utc),
            formats=[FormatEnum.IMAX_LASER],
        ),
        _make_candidate(
            showtime_id="st-cached-std",
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 50, tzinfo=timezone.utc),
            formats=[FormatEnum.STANDARD],
        ),
    ]

    settings = _make_settings(tmp_path)
    provider = RecordingShowtimeProvider({("amc-lincoln-square-13", day): cands})
    fetcher = RecordingSeatMapFetcher(default_payload=recliner)
    created_governors: list[RateGovernor] = []

    def _gov_factory(cap: int) -> RateGovernor:
        gov = RateGovernor(max_seat_fetches=cap, min_jitter_s=0.0, max_jitter_s=0.0)
        created_governors.append(gov)
        return gov

    with CacheStore(settings.db_path) as cache:
        # Pre-warm st-cached-std in seatmaps_cache
        cache.set_seatmap("st-cached-std", recliner)

        async with Orchestrator(
            settings,
            registry=registry,
            cache_store=cache,
            showtime_provider=provider,
            seatmap_fetcher=fetcher,
            rate_governor_factory=_gov_factory,
        ) as orch:
            query = _make_query(
                start_date=day,
                end_date=day,
                theaters=["amc-lincoln-square-13"],
                max_seat_fetches=3,
                min_sightline_score=0.0,
            )
            final = await orch.search(query)

            # Cache hit scored first + 3 highest-priority uncached fetched => 4 scored total
            assert fetcher.fetched_ids == ["st-imax70-4", "st-dolby-3", "st-imax-5"]
            assert len(final.results) == 4
            assert created_governors[0].seat_fetches_used == 3

            # Second run with fresh=True bypasses seatmaps_cache and uses a fresh RateGovernor!
            fetcher.fetched_ids.clear()
            final_fresh = await orch.search(query, fresh=True)
            assert len(created_governors) == 2
            assert fetcher.fetched_ids == ["st-imax70-4", "st-dolby-3", "st-imax-5"]
            assert len(final_fresh.results) == 3


async def test_stage2_and_stage3_waf_fallback_and_schema_drift_isolation(
    tmp_path: Path,
    registry: NYCRegistry,
) -> None:
    recliner = _load_fixture_payload("small_recliner.json")
    day = date(2026, 12, 1)

    st_ok = _make_candidate(
        showtime_id="st-ok-84",
        theater_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    st_drift = _make_candidate(
        showtime_id="st-drift-84",
        theater_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    st_fallback = _make_candidate(
        showtime_id="st-fb-emp",
        theater_slug="amc-empire-25",
        theater_name="AMC Empire 25",
        formats=[FormatEnum.DOLBY],
        seating=[SeatingEnum.RECLINER],
    )

    primary = RecordingShowtimeProvider(
        {
            ("amc-lincoln-square-13", day): WAFBlockedError("403 Cloudflare"),
            ("amc-empire-25", day): ShowtimeFetchError("Primary RSC timeout"),
            ("amc-84th-street-6", day): [st_ok, st_drift],
        }
    )
    fallback = RecordingShowtimeProvider(
        {
            ("amc-lincoln-square-13", day): WAFBlockedError("Fallback blocked too"),
            ("amc-empire-25", day): [st_fallback],
        }
    )
    fetcher = RecordingSeatMapFetcher(
        {
            "st-drift-84": SchemaDriftError(
                "missing seatingLayout",
                showtime_id="st-drift-84",
                validation_errors=["missing seatingLayout"],
            ),
            "st-ok-84": recliner,
            "st-fb-emp": WAFChallengeError("Challenge on Empire"),
        }
    )

    async with Orchestrator(
        _make_settings(tmp_path / "resilience"),
        registry=registry,
        showtime_provider=primary,
        fallback_showtime_provider=fallback,
        seatmap_fetcher=fetcher,
        rate_governor_factory=lambda cap: RateGovernor(
            max_seat_fetches=cap, min_jitter_s=0.0, max_jitter_s=0.0
        ),
    ) as orch:
        final = await orch.search(
            _make_query(
                start_date=day,
                end_date=day,
                theaters=["amc-lincoln-square-13", "amc-empire-25", "amc-84th-street-6"],
                min_sightline_score=0.0,
            )
        )

    assert [r.showtime.showtime_id for r in final.results] == ["st-ok-84"]

    # If ALL Stage 3 fetches fail, diagnostic surfaces seat-map error context
    all_fail_fetcher = RecordingSeatMapFetcher(
        {
            "st-ok-84": SchemaDriftError(
                "drift",
                showtime_id="st-ok-84",
                validation_errors=["drift"],
            ),
            "st-drift-84": CircuitBreakerOpenError("circuit open"),
        }
    )
    async with Orchestrator(
        _make_settings(tmp_path / "allfail"),
        registry=registry,
        showtime_provider=RecordingShowtimeProvider({("amc-84th-street-6", day): [st_ok, st_drift]}),
        seatmap_fetcher=all_fail_fetcher,
        rate_governor_factory=lambda cap: RateGovernor(
            max_seat_fetches=cap, min_jitter_s=0.0, max_jitter_s=0.0
        ),
    ) as orch:
        fail_final = await orch.search(
            _make_query(
                start_date=day,
                end_date=day,
                theaters=["amc-84th-street-6"],
            )
        )
    assert fail_final.results == []
    assert fail_final.diagnostic is not None
    assert fail_final.diagnostic.eliminated_at_stage == "stage3"
    assert "seat-map fetch error" in fail_final.diagnostic.reason


# ---------------------------------------------------------------------------
# Full 4-Real-Fixture Funnel, Progress Streaming & Zero-Scrape Toggling
# ---------------------------------------------------------------------------


async def test_full_4_real_fixtures_streaming_ttl_and_zero_scrape_toggle(
    tmp_path: Path,
    registry: NYCRegistry,
) -> None:
    p_imax = _load_fixture_payload("lincoln_square_imax.json")
    p_dolby = _load_fixture_payload("dolby_split_level.json")
    p_laser = _load_fixture_payload("standard_stadium_laser.json")
    p_recliner = _load_fixture_payload("small_recliner.json")

    day = date(2026, 12, 1)
    cands = [
        _make_candidate(
            showtime_id=p_imax.showtime_id,
            theater_slug="amc-lincoln-square-13",
            theater_name="AMC Lincoln Square 13",
            starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.IMAX_LASER],
            seating=[SeatingEnum.RESERVED],
        ),
        _make_candidate(
            showtime_id=p_dolby.showtime_id,
            theater_slug="amc-lincoln-square-13",
            theater_name="AMC Lincoln Square 13",
            starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.DOLBY],
            seating=[SeatingEnum.RECLINER],
        ),
        _make_candidate(
            showtime_id=p_laser.showtime_id,
            theater_slug="amc-orpheum-7",
            theater_name="AMC Orpheum 7",
            starts_at_utc=datetime(2026, 12, 2, 2, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.LASER],
            seating=[SeatingEnum.CLUB_ROCKER],
        ),
        _make_candidate(
            showtime_id=p_recliner.showtime_id,
            theater_slug="amc-84th-street-6",
            theater_name="AMC 84th Street 6",
            starts_at_utc=datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.LASER],
            seating=[SeatingEnum.RECLINER],
        ),
    ]

    clock = FakeClock(10_000.0)
    settings = _make_settings(tmp_path)
    provider = RecordingShowtimeProvider(
        {
            ("amc-lincoln-square-13", day): [cands[0], cands[1]],
            ("amc-orpheum-7", day): [cands[2]],
            ("amc-84th-street-6", day): [cands[3]],
        }
    )
    fetcher = RecordingSeatMapFetcher(
        {
            p_imax.showtime_id: p_imax,
            p_dolby.showtime_id: p_dolby,
            p_laser.showtime_id: p_laser,
            p_recliner.showtime_id: p_recliner,
        }
    )

    with CacheStore(settings.db_path, clock_fn=clock) as cache:
        async with Orchestrator(
            settings,
            registry=registry,
            cache_store=cache,
            showtime_provider=provider,
            seatmap_fetcher=fetcher,
            clock_fn=clock,
            rate_governor_factory=lambda cap: RateGovernor(
                max_seat_fetches=cap, min_jitter_s=0.0, max_jitter_s=0.0
            ),
        ) as orch:
            q = _make_query(
                start_date=day,
                end_date=day,
                theaters=["amc-lincoln-square-13", "amc-orpheum-7", "amc-84th-street-6"],
                party_size=2,
                min_sightline_score=75.0,
                group_by="rank",
            )
            events: list[SearchProgressEvent] = [e async for e in orch.run_search(q)]

            assert events[0].stage == "stage1"
            assert events[1].stage == "stage2"
            assert events[1].total_to_check == 4
            stage3_events = [e for e in events if e.stage == "stage3"]
            assert [e.checked_count for e in stage3_events] == [1, 2, 3, 4]
            final = events[-1]
            assert final.stage == "complete"
            assert final.is_final is True
            assert final.query_hash == q.query_hash()
            assert final.snapshot is not None
            assert len(final.snapshot.all_scored) == 4
            # Only small_recliner (~79.97) passes >= 75.0
            assert [r.showtime.showtime_id for r in final.results] == [p_recliner.showtime_id]
            assert len(provider.calls) == 3
            assert len(fetcher.fetched_ids) == 4

            # Zero-scrape toggle: rank -> date & Lower Score (-10 -> 65.0)
            provider.calls.clear()
            fetcher.fetched_ids.clear()

            view = orch.get_cached_view(
                q.short_hash(),
                group_by="date",
                min_sightline_score=65.0,
            )
            assert view is not None
            snap, toggled_results, toggled_diag = view
            assert toggled_diag is None
            assert {r.showtime.showtime_id for r in toggled_results} == {
                p_recliner.showtime_id,
                p_laser.showtime_id,
            }
            assert provider.calls == []
            assert fetcher.fetched_ids == []

            # Class-level & instance-level rescore_from_snapshot parity
            cls_res, cls_diag = Orchestrator.rescore_from_snapshot(
                snap, min_sightline_score=65.0, group_by="both"
            )
            fn_res, fn_diag = rescore_from_snapshot(
                snap, min_sightline_score=65.0, group_by="both"
            )
            inst_res, inst_diag = orch.rescore_from_snapshot(
                q.short_hash(), min_sightline_score=65.0, group_by="both"
            )
            assert cls_diag is None and fn_diag is None and inst_diag is None
            assert [r.showtime.showtime_id for r in cls_res] == [
                r.showtime.showtime_id for r in fn_res
            ] == [r.showtime.showtime_id for r in inst_res]

            # After +181s: seatmaps_cache (3m) expired, showtimes_cache (30m) STILL warm!
            # run_search must re-fetch seat maps instead of returning stale 10m snapshot.
            clock.advance(181.0)
            await orch.search(q)
            assert provider.calls == []
            assert len(fetcher.fetched_ids) == 4

            # After +601s from last snapshot save: query_snapshots expired -> None
            clock.advance(601.0)
            assert orch.get_cached_view(q.query_hash()) is None


async def test_internal_browser_pool_closed_even_on_stream_failure(
    tmp_path: Path,
    registry: NYCRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_calls = 0

    class DummyPool:
        async def close(self) -> None:
            nonlocal closed_calls
            closed_calls += 1

    monkeypatch.setattr("src.app.orchestrator.BrowserPool.from_settings", lambda s: DummyPool())

    day = date(2026, 12, 1)
    cand = _make_candidate(showtime_id="boom-1", theater_slug="amc-84th-street-6")
    provider = RecordingShowtimeProvider({("amc-84th-street-6", day): [cand]})

    async def _exploding_streamer(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise RuntimeError("Unexpected stream crash")
        yield  # pragma: no cover

    monkeypatch.setattr("src.app.orchestrator.stream_seat_maps", _exploding_streamer)

    async with Orchestrator(
        _make_settings(tmp_path),
        registry=registry,
        showtime_provider=provider,
    ) as orch:
        with pytest.raises(RuntimeError, match="Unexpected stream crash"):
            await orch.search(
                _make_query(start_date=day, end_date=day, theaters=["amc-84th-street-6"])
            )

    assert closed_calls == 1


async def test_stage2_recovers_from_playwright_driver_disconnect(
    tmp_path: Path,
    registry: NYCRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_calls = 0

    class DummyPool:
        async def close(self) -> None:
            nonlocal closed_calls
            closed_calls += 1

    monkeypatch.setattr("src.app.orchestrator.BrowserPool.from_settings", lambda s: DummyPool())

    async def _disconnect(*args: Any, **kwargs: Any) -> list[ShowtimeCandidate]:
        raise Exception("Connection closed while reading from the driver")

    monkeypatch.setattr(
        "src.app.orchestrator.PlaywrightShowtimeProvider.fetch_theater_showtimes",
        _disconnect,
    )

    day = date(2026, 12, 1)
    async with Orchestrator(
        _make_settings(tmp_path),
        registry=registry,
    ) as orch:
        final = await orch.search(
            _make_query(start_date=day, end_date=day, theaters=["amc-84th-street-6"])
        )

    assert final.is_final is True
    assert final.results == []
    assert final.diagnostic is not None
    assert "Stage 2 fetch error" in final.diagnostic.reason
    assert closed_calls == 1
