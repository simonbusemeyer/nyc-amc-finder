"""Offline end-to-end tests for the `amc` Typer CLI (`src/interfaces/cli.py`)."""

from __future__ import annotations

import json
import re
import socket
from datetime import date, datetime, timezone
from typing import Any

import httpx
import pytest

from src.app.cache_store import CacheStore
from src.config import Settings
from src.models.schemas import FormatEnum, SeatingEnum
from tests.e2e.conftest import (
    OfflineCliRunner,
    make_raw_amc_payload,
    make_showtime_candidate,
)


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    real_socket = socket.socket

    def _deny_inet(*args: Any, **kwargs: Any) -> Any:
        family = kwargs.get("family", args[0] if args else socket.AF_INET)
        if family == socket.AF_UNIX:
            return real_socket(*args, **kwargs)
        raise AssertionError("Network calls are strictly forbidden in offline E2E CLI tests")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network calls are strictly forbidden in offline E2E CLI tests")

    monkeypatch.setattr(socket, "socket", _deny_inet)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "request", _deny)


def _four_fixture_setup(
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
) -> tuple[Any, Any]:
    p_imax = make_raw_amc_payload(archetype="lincoln_square_imax", prefer_fixture=True)
    p_dolby = make_raw_amc_payload(archetype="dolby_split_level", prefer_fixture=True)
    p_laser = make_raw_amc_payload(archetype="standard_stadium_laser", prefer_fixture=True)
    p_rec = make_raw_amc_payload(archetype="small_recliner", prefer_fixture=True)

    day = date(2026, 12, 1)
    cands_lincoln = [
        make_showtime_candidate(
            showtime_id=p_imax["showtime_id"],
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),  # Dec 1 19:00 EST
            formats=[FormatEnum.IMAX_LASER],
            seating=[SeatingEnum.RESERVED],
            auditorium="IMAX Auditorium 13",
        ),
        make_showtime_candidate(
            showtime_id=p_dolby["showtime_id"],
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),  # Dec 1 20:00 EST
            formats=[FormatEnum.DOLBY],
            seating=[SeatingEnum.RECLINER],
            auditorium="Dolby Cinema 2",
        ),
    ]
    cand_orpheum = make_showtime_candidate(
        showtime_id=p_laser["showtime_id"],
        theater_slug="amc-orpheum-7",
        starts_at_utc=datetime(2026, 12, 2, 5, 10, tzinfo=timezone.utc),  # Dec 2 00:10 EST
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
        auditorium="Auditorium 3",
    )
    cand_84th = make_showtime_candidate(
        showtime_id=p_rec["showtime_id"],
        theater_slug="amc-84th-street-6",
        starts_at_utc=datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc),  # Dec 1 22:00 EST
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
        auditorium="Auditorium 4",
    )

    provider = fake_showtime_provider(
        {
            ("amc-lincoln-square-13", day): cands_lincoln,
            ("amc-orpheum-7", day): [cand_orpheum],
            ("amc-orpheum-7", date(2026, 12, 2)): [cand_orpheum],
            ("amc-84th-street-6", day): [cand_84th],
        }
    )
    fetcher = fake_seatmap_fetcher(
        {
            p_imax["showtime_id"]: p_imax,
            p_dolby["showtime_id"]: p_dolby,
            p_laser["showtime_id"]: p_laser,
            p_rec["showtime_id"]: p_rec,
        }
    )
    return provider, fetcher


async def _noop_sleep(_seconds: float) -> None:
    return None


def test_cli_search_and_zero_scrape_view_across_fixtures(
    cli_runner: OfflineCliRunner,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
) -> None:
    provider, fetcher = _four_fixture_setup(fake_showtime_provider, fake_seatmap_fetcher)

    res = cli_runner.invoke(
        [
            "search",
            "Dune: Part Two",
            "--start",
            "2026-12-01",
            "--end",
            "2026-12-02",
            "--theater",
            "amc-lincoln-square-13",
            "--theater",
            "amc-orpheum-7",
            "--theater",
            "amc-84th-street-6",
            "--party",
            "2",
            "--min-score",
            "75",
            "--max-heatmap-cols",
            "22",
        ],
        showtime_provider=provider,
        seatmap_fetcher=fetcher,
        sleep_fn=_noop_sleep,
    )
    assert res.exit_code == 0, res.clean_stdout
    assert "Global Sightline & Format Leaderboard" in res.clean_stdout
    assert "AMC 84th Street 6" in res.clean_stdout
    assert "★" in res.clean_stdout
    assert "AMC Orpheum 7" not in res.clean_stdout  # 70.11 < 75.0
    assert len(provider.call_log) == 6
    assert len(fetcher.fetch_log) == 4

    match = re.search(r"Snapshot:\s+([0-9a-f]{12})", res.clean_stdout)
    assert match is not None, res.clean_stdout
    short_hash = match.group(1)

    # Reset call logs and verify `amc view` performs ZERO network/scrape calls
    provider.reset_log()
    fetcher.reset_log()

    view_res = cli_runner.invoke(
        [
            "view",
            short_hash,
            "--group-by",
            "date",
            "--min-score",
            "65",
            "--ascii",
        ],
        showtime_provider=provider,
        seatmap_fetcher=fetcher,
    )
    assert view_res.exit_code == 0, view_res.clean_stdout
    assert provider.call_log == []
    assert fetcher.fetch_log == []
    assert "2026-12-01 (Tuesday)" in view_res.clean_stdout
    assert "2026-12-02 (Wednesday)" in view_res.clean_stdout
    assert "AMC 84th Street 6" in view_res.clean_stdout
    assert "AMC Orpheum 7" in view_res.clean_stdout
    assert "*" in view_res.clean_stdout

    # JSON output mode on cached view
    json_res = cli_runner.invoke(
        ["view", short_hash, "--min-score", "65", "--json"],
        showtime_provider=provider,
        seatmap_fetcher=fetcher,
    )
    assert json_res.exit_code == 0
    payload = json.loads(json_res.clean_stdout)
    assert len(payload["results"]) == 2


def test_cli_search_json_diagnostics_and_flags(
    cli_runner: OfflineCliRunner,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
) -> None:
    provider, fetcher = _four_fixture_setup(fake_showtime_provider, fake_seatmap_fetcher)

    # Stage 1 elimination (Queens has 0 NYC AMC theaters)
    res_s1 = cli_runner.invoke(
        [
            "search",
            "Dune",
            "--date",
            "2026-12-01",
            "--borough",
            "Queens",
        ],
        showtime_provider=provider,
        seatmap_fetcher=fetcher,
        sleep_fn=_noop_sleep,
    )
    assert res_s1.exit_code == 0
    assert "No Qualifying Showtimes" in res_s1.clean_stdout
    assert "stage1" in res_s1.clean_stdout
    assert provider.call_log == []

    # High threshold yields near-miss diagnostic + JSON output
    res_json = cli_runner.invoke(
        [
            "search",
            "Dune",
            "--start",
            "2026-12-01",
            "--days",
            "2",
            "--dow",
            "tue,wed",
            "--window",
            "18:00-23:59",
            "--theater",
            "amc-84th-street-6",
            "--party",
            "2",
            "--min-score",
            "95",
            "--json",
        ],
        showtime_provider=provider,
        seatmap_fetcher=fetcher,
        sleep_fn=_noop_sleep,
    )
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.clean_stdout)
    assert parsed["results"] == []
    assert parsed["diagnostic"]["eliminated_at_stage"] == "stage3"
    assert parsed["diagnostic"]["highest_near_miss_score"] is not None


def test_cli_theaters_view_missing_cache_purge_and_bot_fail_closed(
    cli_runner: OfflineCliRunner,
    isolated_settings: Settings,
) -> None:
    th_res = cli_runner.invoke(
        ["theaters", "--borough", "Manhattan", "--format", "imax", "--seating", "recliner", "--strict"]
    )
    assert th_res.exit_code == 0
    assert "AMC Lincoln Square 13" in th_res.clean_stdout
    assert "AMC Orpheum 7" not in th_res.clean_stdout

    miss_res = cli_runner.invoke(["view", "deadbeef0000"])
    assert miss_res.exit_code == 1
    assert "not found" in miss_res.clean_stdout.lower()

    with CacheStore(isolated_settings.db_path) as store:
        store.set_showtimes("amc-orpheum-7", date(2026, 12, 1), [], ttl_seconds=-1.0)
    purge_res = cli_runner.invoke(["cache-purge"])
    assert purge_res.exit_code == 0
    assert "Purged 1" in purge_res.clean_stdout

    # Fail-closed bot command when TELEGRAM_BOT_TOKEN or ALLOWED_TELEGRAM_USER_ID is empty
    bad_settings = isolated_settings.model_copy(
        update={"telegram_bot_token": None, "allowed_telegram_user_id": None}
    )
    bad_runner = OfflineCliRunner(bad_settings, cli_runner._monkeypatch)
    bot_res = bad_runner.invoke(["bot"])
    assert bot_res.exit_code == 1
    assert "Missing TELEGRAM_BOT_TOKEN" in bot_res.clean_stdout
