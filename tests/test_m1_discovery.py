from __future__ import annotations

import json
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import ValidationError

from src.config import Settings, load_settings
from src.discovery.attribute_mapper import normalize_attributes
from src.discovery.movie_resolver import (
    MatchKind,
    MovieCandidate,
    MovieResolver,
    extract_movies_from_rsc_html,
    extract_next_f_chunks,
    parse_rsc_flight_stream,
    resolve_rsc_refs,
    score_movie_match,
)
from src.discovery.registry import (
    DEFAULT_REGISTRY_PATH,
    filter_theaters_for_query,
    load_registry,
    resolve_sightline_params,
)
from src.discovery.showtime_fetcher import (
    OfficialAmcApiProvider,
    PlaywrightShowtimeProvider,
    ShowtimeFetchError,
    WAFBlockedError,
    build_theater_showtimes_url,
    detect_waf_block,
    filter_showtimes,
    parse_showtimes_from_rsc_html,
    prioritize_showtimes,
)
from src.models.schemas import (
    FormatEnum,
    NYCRegistry,
    SeatMapPayload,
    SeatingEnum,
    ShowtimeCandidate,
    ShowtimeQuery,
)

NY_TZ = ZoneInfo("America/New_York")


def _wrap_next_f(payload_lines: list[str]) -> str:
    scripts = "\n".join(
        f"<script>self.__next_f.push([1,{json.dumps(line)}])</script>"
        for line in payload_lines
    )
    return f"<html><head></head><body>{scripts}</body></html>"


def _make_candidate(
    *,
    showtime_id: str,
    movie_title: str = "Dune: Part Two",
    movie_slug: str = "dune-part-two-75341",
    movie_id: int | None = 75341,
    theater_slug: str = "amc-lincoln-square-13",
    theater_name: str = "AMC Lincoln Square 13",
    borough: str = "Manhattan",
    starts_at_utc: datetime,
    formats: list[FormatEnum] | None = None,
    seating: list[SeatingEnum] | None = None,
    is_sold_out: bool = False,
) -> ShowtimeCandidate:
    return ShowtimeCandidate(
        showtime_id=showtime_id,
        movie_title=movie_title,
        movie_slug=movie_slug,
        movie_id=movie_id,
        theater_slug=theater_slug,
        theater_name=theater_name,
        borough=borough,
        starts_at_utc=starts_at_utc,
        formats=formats or [FormatEnum.STANDARD],
        seating=seating or [SeatingEnum.RESERVED],
        is_sold_out=is_sold_out,
    )


# ---------------------------------------------------------------------------
# Group 1: ShowtimeQuery & Schemas
# ---------------------------------------------------------------------------


def test_showtime_query_14_day_boundary() -> None:
    same_day = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 1),
        end_date=date(2026, 11, 1),
    )
    assert (same_day.end_date - same_day.start_date).days == 0

    fourteen_days = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 1),
        end_date=date(2026, 11, 14),
    )
    assert (fourteen_days.end_date - fourteen_days.start_date).days == 13


def test_showtime_query_invalid_bounds() -> None:
    # 15 calendar days inclusive (diff == 14) must fail
    with pytest.raises(ValidationError):
        ShowtimeQuery(
            movie_query="Dune",
            start_date=date(2026, 11, 1),
            end_date=date(2026, 11, 15),
        )

    # end < start must fail
    with pytest.raises(ValidationError):
        ShowtimeQuery(
            movie_query="Dune",
            start_date=date(2026, 11, 10),
            end_date=date(2026, 11, 9),
        )

    # Empty movie_query
    with pytest.raises(ValidationError):
        ShowtimeQuery(
            movie_query="   ",
            start_date=date(2026, 11, 1),
            end_date=date(2026, 11, 2),
        )

    # Invalid party_size, min_sightline_score, max_seat_fetches, days_of_week
    for bad_kwargs in (
        {"party_size": 0},
        {"min_sightline_score": 101.0},
        {"min_sightline_score": -0.1},
        {"max_seat_fetches": 0},
        {"days_of_week": [7]},
        {"days_of_week": [-1]},
        {"time_window": (time(22, 0), time(18, 0))},
        {"time_window": (time(19, 0), time(19, 0))},
    ):
        with pytest.raises(ValidationError):
            ShowtimeQuery(
                movie_query="Dune",
                start_date=date(2026, 11, 1),
                end_date=date(2026, 11, 2),
                **bad_kwargs,
            )


def test_query_hash_invariance_and_sensitivity() -> None:
    base = ShowtimeQuery(
        movie_query="Dune: Part Two",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 30),
        days_of_week=[5, 6],
        time_window=(time(18, 0), time(22, 30)),
        boroughs=["Manhattan", "Bronx"],
        theaters=["amc-lincoln-square-13", "amc-empire-25"],
        formats=[FormatEnum.IMAX, FormatEnum.DOLBY],
        seating=[SeatingEnum.RECLINER, SeatingEnum.CLUB_ROCKER],
        filter_mode="ANY_MATCH",
        party_size=2,
        min_sightline_score=75.0,
        exclude_accessible=True,
        group_by="rank",
        max_seat_fetches=40,
    )

    reordered_and_view_changed = ShowtimeQuery(
        movie_query="  dune: part two ",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 30),
        days_of_week=[6, 5, 5],
        time_window=(time(18, 0), time(22, 30)),
        boroughs=["bronx", "MANHATTAN", "  "],
        theaters=["AMC-EMPIRE-25", "amc-lincoln-square-13"],
        formats=[FormatEnum.DOLBY, FormatEnum.IMAX, FormatEnum.DOLBY],
        seating=[SeatingEnum.CLUB_ROCKER, SeatingEnum.RECLINER],
        filter_mode="ANY_MATCH",
        party_size=2,
        min_sightline_score=65.0,
        exclude_accessible=True,
        group_by="date",
        max_seat_fetches=40,
    )
    assert base.query_hash() == reordered_and_view_changed.query_hash()
    assert base.model_copy(update={"group_by": "both"}).query_hash() == base.query_hash()

    short = base.short_hash()
    assert len(short) == 12
    assert len(f"view:date:{short}".encode("utf-8")) <= 64

    # Changes to search-affecting fields must alter the hash
    mutated_cases = [
        {"movie_query": "Anora"},
        {"start_date": date(2026, 11, 29)},
        {"end_date": date(2026, 12, 1)},
        {"formats": [FormatEnum.IMAX]},
        {"seating": [SeatingEnum.RECLINER]},
        {"filter_mode": "STRICT_ALL"},
        {"party_size": 3},
        {"exclude_accessible": False},
        {"time_window": (time(19, 0), time(22, 30))},
        {"max_seat_fetches": 25},
        {"days_of_week": None},
    ]
    for patch in mutated_cases:
        modified = base.model_copy(update=patch)
        assert modified.query_hash() != base.query_hash(), f"Hash did not change for {patch}"


def test_seat_map_payload_and_candidate_validation() -> None:
    candidate = ShowtimeCandidate(
        showtime_id=148392679,
        movie_title="Disney's Hexed",
        movie_slug="disney-s-hexed-72478",
        movie_id=72478,
        theater_slug="amc-lincoln-square-13",
        theater_name="AMC Lincoln Square 13",
        borough="Manhattan",
        starts_at_utc=datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc),
    )
    assert candidate.showtime_id == "148392679"
    assert candidate.starts_at_nyc == datetime(2026, 11, 28, 19, 30, tzinfo=NY_TZ)
    assert candidate.booking_url == "https://www.amctheatres.com/showtimes/148392679/seats"

    payload = SeatMapPayload.model_validate(
        {
            "showtime_id": 148392679,
            "theatre_slug": "amc-lincoln-square-13",
            "auditorium": "Auditorium 13",
            "seatingLayout": {
                "rows": 2,
                "columns": 6,
                "error": None,
                "seats": [
                    {
                        "available": True,
                        "column": 0,
                        "row": 0,
                        "name": "A1",
                        "type": "CanReserve",
                        "seatTier": "Regular",
                        "shouldDisplay": True,
                    },
                    {
                        "available": True,
                        "column": 1,
                        "row": 0,
                        "name": "A2",
                        "type": "LoveSeatLeft",
                        "seatTier": "Premium",
                        "shouldDisplay": True,
                    },
                    {
                        "available": False,
                        "column": 2,
                        "row": 0,
                        "name": "A3",
                        "type": "LoveSeatRight",
                    },
                    {
                        "available": True,
                        "column": 3,
                        "row": 0,
                        "name": "A4",
                        "type": "Wheelchair",
                    },
                    {
                        "available": True,
                        "column": 4,
                        "row": 0,
                        "name": "A5",
                        "type": "Companion",
                    },
                    {
                        "available": False,
                        "column": 5,
                        "row": 0,
                        "name": "",
                        "type": "NotASeat",
                        "shouldDisplay": False,
                    },
                ],
            },
        }
    )
    assert payload.showtime_id == "148392679"
    assert payload.rows == 2
    assert payload.columns == 6
    assert len(payload.seats) == 6
    assert payload.seats[1].seat_tier == "Premium"
    assert payload.seats[5].should_display is False

    # StrictBool rejects string "true"
    with pytest.raises(ValidationError):
        SeatMapPayload.model_validate(
            {
                "showtime_id": "1",
                "seatingLayout": {
                    "rows": 1,
                    "columns": 1,
                    "seats": [
                        {
                            "available": "true",
                            "column": 0,
                            "row": 0,
                            "name": "A1",
                            "type": "CanReserve",
                        }
                    ],
                },
            }
        )

    # Non-null error in seatingLayout raises ValidationError
    with pytest.raises(ValidationError):
        SeatMapPayload.model_validate(
            {
                "showtime_id": "1",
                "seatingLayout": {
                    "rows": 1,
                    "columns": 1,
                    "error": "Seat map unavailable",
                    "seats": [
                        {
                            "available": True,
                            "column": 0,
                            "row": 0,
                            "name": "A1",
                            "type": "CanReserve",
                        }
                    ],
                },
            }
        )


# ---------------------------------------------------------------------------
# Group 2: .env.txt & Config Loader
# ---------------------------------------------------------------------------


def _clear_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "TELEGRAM_BOT_TOKEN",
        "ALLOWED_TELEGRAM_USER_ID",
        "AMC_API_KEY",
        "PROXY_URL",
        "AMC_DB_PATH",
        "AMC_DEAD_LETTER_DIR",
        "AMC_BROWSER_PROFILE_DIR",
        "AMC_REGISTRY_PATH",
        "AMC_HEADLESS",
    ):
        monkeypatch.delenv(var, raising=False)


def test_load_settings_from_env_txt_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_vars(monkeypatch)
    (tmp_path / ".env.txt").write_text(
        "TELEGRAM_BOT_TOKEN=fake_bot_token_123\nALLOWED_TELEGRAM_USER_ID=987654321\n",
        encoding="utf-8",
    )

    settings = load_settings(base_dir=tmp_path)
    assert isinstance(settings, Settings)
    assert settings.telegram_bot_token == "fake_bot_token_123"
    assert settings.allowed_telegram_user_id == 987654321
    assert settings.amc_api_key is None
    assert settings.proxy_url is None
    assert settings.db_path == (tmp_path / "data/cache.db").resolve()
    assert settings.dead_letter_dir == (tmp_path / "data/dead_letter").resolve()
    assert "fake_bot_token_123" not in repr(settings)


def test_load_settings_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_vars(monkeypatch)
    (tmp_path / ".env.txt").write_text(
        "TELEGRAM_BOT_TOKEN=from_env_txt\n"
        "ALLOWED_TELEGRAM_USER_ID=111111\n"
        "AMC_API_KEY=api_from_txt\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "TELEGRAM_BOT_TOKEN=from_dotenv\n"
        "ALLOWED_TELEGRAM_USER_ID=222222\n"
        "AMC_API_KEY=\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AMC_API_KEY", "api_from_environ")
    monkeypatch.setenv("PROXY_URL", "http://proxy.local:8080")
    monkeypatch.setenv("AMC_HEADLESS", "false")

    settings = load_settings(base_dir=tmp_path)
    assert settings.telegram_bot_token == "from_dotenv"
    assert settings.allowed_telegram_user_id == 222222
    assert settings.amc_api_key == "api_from_environ"
    assert settings.proxy_url == "http://proxy.local:8080"
    assert settings.headless is False
    assert "api_from_environ" not in repr(settings)
    assert "http://proxy.local:8080" not in repr(settings)


def test_load_settings_optional_keys_default_none_and_invalid_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_vars(monkeypatch)
    empty_settings = load_settings(base_dir=tmp_path)
    assert empty_settings.telegram_bot_token is None
    assert empty_settings.allowed_telegram_user_id is None
    assert empty_settings.amc_api_key is None
    assert empty_settings.proxy_url is None

    (tmp_path / ".env.txt").write_text(
        "ALLOWED_TELEGRAM_USER_ID=not_an_int_secret\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_info:
        load_settings(base_dir=tmp_path)
    assert "not_an_int_secret" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Group 3: NYC Registry & Stage 1 Pruning
# ---------------------------------------------------------------------------


def test_registry_loads_all_11_nyc_venues() -> None:
    project_root = Path(__file__).resolve().parent.parent
    assert not (project_root / "nyc_registry.json").exists()
    assert DEFAULT_REGISTRY_PATH.is_file()

    registry = load_registry()
    assert len(registry.theaters) == 11
    boroughs = {t.borough for t in registry.theaters}
    assert boroughs == {"Manhattan", "Bronx", "Staten Island"}
    assert set(registry.format_priority_bonus.keys()) == set(FormatEnum)
    assert registry.format_priority_bonus[FormatEnum.SCREENX] == 55.0
    assert registry.format_priority_bonus[FormatEnum.STANDARD] == 40.0


def test_lincoln_square_imax_sightline_override() -> None:
    registry = load_registry()

    for fmt in (FormatEnum.IMAX, FormatEnum.IMAX_LASER, FormatEnum.IMAX_70MM):
        params = resolve_sightline_params("amc-lincoln-square-13", [fmt], registry)
        assert params.r_star == pytest.approx(0.72)

    orpheum_std = resolve_sightline_params("amc-orpheum-7", [FormatEnum.STANDARD], registry)
    assert orpheum_std.r_star == pytest.approx(0.62)

    # Verify inheritance works even if "IMAX" key is absent from sightline_overrides
    raw_dict = registry.model_dump()
    for theater_dict in raw_dict["theaters"]:
        if theater_dict["slug"] == "amc-lincoln-square-13":
            theater_dict["sightline_overrides"].pop("IMAX", None)
    stripped_registry = NYCRegistry.model_validate(raw_dict)
    inherited = resolve_sightline_params("amc-lincoln-square-13", [FormatEnum.IMAX], stripped_registry)
    assert inherited.r_star == pytest.approx(0.72)


def test_stage1_pruning_any_match_vs_strict_all() -> None:
    registry = load_registry()

    strict_query = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        formats=[FormatEnum.IMAX],
        seating=[SeatingEnum.RECLINER],
        filter_mode="STRICT_ALL",
    )
    strict_slugs = {t.slug for t in filter_theaters_for_query(registry, strict_query)}
    assert strict_slugs == {
        "amc-lincoln-square-13",
        "amc-empire-25",
        "amc-34th-street-14",
        "amc-kips-bay-15",
        "amc-staten-island-11",
    }
    assert "amc-84th-street-6" not in strict_slugs
    assert "amc-orpheum-7" not in strict_slugs

    any_query = strict_query.model_copy(update={"filter_mode": "ANY_MATCH"})
    any_slugs = {t.slug for t in filter_theaters_for_query(registry, any_query)}
    assert len(any_slugs) == 10
    assert "amc-84th-street-6" in any_slugs
    assert "amc-orpheum-7" not in any_slugs


def test_stage1_pruning_borough_closing_and_inactive() -> None:
    registry = load_registry()

    bronx_query = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        boroughs=["THE BRONX"],
    )
    assert [t.slug for t in filter_theaters_for_query(registry, bronx_query)] == [
        "amc-bay-plaza-cinema-13"
    ]

    si_query = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        boroughs=["staten island"],
    )
    assert [t.slug for t in filter_theaters_for_query(registry, si_query)] == [
        "amc-staten-island-11"
    ]

    theater_query = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        theaters=["19th st east", "amc-village-7"],
    )
    assert {t.slug for t in filter_theaters_for_query(registry, theater_query)} == {
        "amc-19th-st-east-6",
        "amc-village-7",
    }

    # Kips Bay closing_scheduled="2026-12-31" boundary
    before_close = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 12, 31),
        end_date=date(2026, 12, 31),
        theaters=["amc-kips-bay-15"],
    )
    assert len(filter_theaters_for_query(registry, before_close)) == 1

    after_close = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2027, 1, 1),
        end_date=date(2027, 1, 1),
        theaters=["amc-kips-bay-15"],
    )
    assert len(filter_theaters_for_query(registry, after_close)) == 0

    # Inactive theater excluded
    raw_dict = registry.model_dump()
    raw_dict["theaters"][0]["active"] = False
    inactive_reg = NYCRegistry.model_validate(raw_dict)
    all_q = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
    )
    surviving = {t.slug for t in filter_theaters_for_query(inactive_reg, all_q)}
    assert raw_dict["theaters"][0]["slug"] not in surviving


# ---------------------------------------------------------------------------
# Group 4: Attribute Mapper & Dead-Letter
# ---------------------------------------------------------------------------


def test_attribute_mapper_known_codes_and_labels(tmp_path: Path) -> None:
    log_path = tmp_path / "dead_letter" / "attributes.log"

    # Substring trap verification
    dolby_res = normalize_attributes(["dolbycinemaatamcprime"], dead_letter_path=log_path)
    assert dolby_res.formats == [FormatEnum.DOLBY]
    assert FormatEnum.PRIME not in dolby_res.formats

    imax_laser_res = normalize_attributes(["imaxwithlaseratamc"], dead_letter_path=log_path)
    assert imax_laser_res.formats == [FormatEnum.IMAX_LASER]
    assert FormatEnum.LASER not in imax_laser_res.formats

    all_res = normalize_attributes(
        [
            "",
            "   ",
            "none",
            "N/A",
            "imax",
            "IMAX with Laser at AMC",
            "Dolby Cinema at AMC",
            "amcprime",
            "xl",
            "laseratamc",
            "reald3d",
            "screenx",
            "imax70mm",
            "amcclubrockers",
            "reclinerseating",
            "AMC Signature Recliners",
            "reservedseating",
            "opencaption",
            "Open Caption (On-screen Subtitles)",
            "closedcaption",
            "descriptivevideo",
            "amcartisanfilms",
            "hindienglishsubtitle",
        ],
        context="amc-lincoln-square-13:test",
        dead_letter_path=log_path,
    )
    assert set(all_res.formats) == {
        FormatEnum.IMAX,
        FormatEnum.IMAX_LASER,
        FormatEnum.DOLBY,
        FormatEnum.PRIME,
        FormatEnum.XL,
        FormatEnum.LASER,
        FormatEnum.REALD_3D,
        FormatEnum.SCREENX,
        FormatEnum.IMAX_70MM,
    }
    assert set(all_res.seating) == {
        SeatingEnum.CLUB_ROCKER,
        SeatingEnum.RECLINER,
        SeatingEnum.RESERVED,
    }
    assert "OPEN_CAPTION" in all_res.amenities
    assert "CLOSED_CAPTION" in all_res.amenities
    assert "AUDIO_DESCRIPTION" in all_res.amenities
    assert "ARTISAN_FILMS" in all_res.amenities
    assert "SUBTITLE:hindienglishsubtitle" in all_res.amenities
    assert all_res.unrecognized == []
    assert not log_path.exists()


def test_attribute_mapper_unknown_logs_dead_letter(tmp_path: Path) -> None:
    log_path = tmp_path / "dead_letter" / "attributes.log"
    res = normalize_attributes(
        ["mystery_4dx_beta", "pixelated_screen"],
        context="amc-empire-25:999",
        dead_letter_path=log_path,
    )
    assert res.formats == []  # "pixelated_screen" must NOT match XL
    assert res.unrecognized == ["mystery_4dx_beta", "pixelated_screen"]
    assert log_path.is_file()

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["context"] == "amc-empire-25:999"
    assert lines[0]["raw_label"] == "mystery_4dx_beta"
    assert lines[0]["timestamp_utc"].endswith("Z")
    assert lines[1]["raw_label"] == "pixelated_screen"


# ---------------------------------------------------------------------------
# Group 5: RSC Extraction & Showtime Parsing
# ---------------------------------------------------------------------------


def test_extract_next_f_escaped_quotes_and_unicode() -> None:
    payload = '5:{"title":"Disney\'s \\"Hexed\\" \\u2014 NYC","ok":true}\n'
    html = _wrap_next_f([payload])
    chunks = extract_next_f_chunks(html)
    assert chunks == [payload]


def test_parse_showtimes_from_rsc_html_full(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    rsc_obj = {
        "theatre": {
            "slug": "amc-lincoln-square-13",
            "name": "AMC Lincoln Square 13",
            "theatreId": 2116,
            "postalCode": "10023",
        },
        "movies": [
            {
                "name": "Disney's Hexed",
                "slug": "disney-s-hexed-72478",
                "movieId": 72478,
                "showtimes": [
                    {
                        "showtimeId": 148392679,
                        "status": "AlmostFull",
                        "showDateTimeUtc": "2026-11-29T00:30:00.000Z",
                        "auditorium": "Auditorium 13",
                        "attributes": {
                            "edges": [{"node": {"code": "imaxwithlaseratamc"}}]
                        },
                        "showtimeHeaderInfoAttributes": {
                            "edges": [
                                {"node": {"name": "AMC Club Rockers"}},
                                {"node": {"name": "Reserved Seating"}},
                            ]
                        },
                    },
                    {
                        "showtimeId": 148392999,
                        "status": "Sellable",
                        "showDateTimeUtc": "2026-07-05T03:30:00.000Z",
                        "auditorium": "Auditorium 1",
                        "attributes": {"edges": [{"node": {"code": "dolbycinemaatamcprime"}}]},
                        "showtimeHeaderInfoAttributes": {
                            "edges": [{"node": {"name": "AMC Signature Recliners"}}]
                        },
                    },
                ],
            }
        ],
    }
    html = _wrap_next_f(
        [
            '4:{"movies":"$5"}\n',
            f"5:{json.dumps(rsc_obj['movies'])}\n",
            f"6:{json.dumps(rsc_obj['theatre'])}\n",
        ]
    )

    log_path = tmp_path / "attrs.log"
    showtimes = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=log_path)
    assert len(showtimes) == 2

    est_st = next(s for s in showtimes if s.showtime_id == "148392679")
    assert est_st.movie_title == "Disney's Hexed"
    assert est_st.movie_slug == "disney-s-hexed-72478"
    assert est_st.movie_id == 72478
    assert est_st.auditorium == "Auditorium 13"
    assert est_st.is_sold_out is False
    assert est_st.booking_url == "https://www.amctheatres.com/showtimes/148392679/seats"
    assert est_st.starts_at_nyc == datetime(2026, 11, 28, 19, 30, tzinfo=NY_TZ)
    assert est_st.formats == [FormatEnum.IMAX_LASER]
    assert set(est_st.seating) == {SeatingEnum.CLUB_ROCKER, SeatingEnum.RESERVED}

    edt_st = next(s for s in showtimes if s.showtime_id == "148392999")
    assert edt_st.starts_at_nyc == datetime(2026, 7, 4, 23, 30, tzinfo=NY_TZ)
    assert edt_st.formats == [FormatEnum.DOLBY]
    assert edt_st.seating == [SeatingEnum.RECLINER]


async def test_playwright_provider_explicit_date_url_and_no_bare_url() -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    built = build_theater_showtimes_url(lincoln, date(2026, 11, 28))
    assert built.endswith("/showtimes?date=2026-11-28")

    requested_urls: list[str] = []
    rsc_html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "movies": [
                        {
                            "name": "Dune: Part Two",
                            "slug": "dune-part-two-75341",
                            "movieId": 75341,
                            "showtimes": [
                                {
                                    "showtimeId": 555001,
                                    "status": "Sellable",
                                    "showDateTimeUtc": "2026-11-28T21:00:00.000Z",
                                    "attributes": {"edges": [{"node": {"code": "imax"}}]},
                                }
                            ],
                        }
                    ]
                }
            )
            + "\n"
        ]
    )

    async def fake_fetcher(url: str) -> str:
        requested_urls.append(url)
        return rsc_html

    provider = PlaywrightShowtimeProvider(html_fetcher=fake_fetcher)
    results = await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28), movie_query="Dune")
    assert requested_urls == [
        "https://www.amctheatres.com/movie-theatres/new-york-city/amc-lincoln-square-13/showtimes?date=2026-11-28"
    ]
    assert len(results) == 1
    assert results[0].showtime_id == "555001"


def test_waf_soft_error_500_raises_waf_blocked() -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    with pytest.raises(WAFBlockedError):
        parse_showtimes_from_rsc_html(
            "<html><body><h1>ERROR 500</h1><p>This may end up in the outtakes</p></body></html>",
            lincoln,
        )

    with pytest.raises(WAFBlockedError):
        parse_showtimes_from_rsc_html(
            "<html><title>Attention Required! | Cloudflare</title></html>",
            lincoln,
        )


async def test_official_amc_api_provider_mock_transport(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    seen_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-AMC-Vendor-Key", ""))
        if request.url.path == "/v2/theatres":
            return httpx.Response(
                200,
                json={
                    "_embedded": {
                        "theatres": [
                            {
                                "id": 2116,
                                "slug": "amc-lincoln-square-13",
                                "name": "AMC Lincoln Square 13",
                            }
                        ]
                    }
                },
            )
        if request.url.path == "/v2/theatres/2116/showtimes/11-28-2026":
            return httpx.Response(
                200,
                json={
                    "_embedded": {
                        "showtimes": [
                            {
                                "id": 148392679,
                                "movieName": "Disney's Hexed",
                                "movieSlug": "disney-s-hexed-72478",
                                "movieId": 72478,
                                "showDateTimeUtc": "2026-11-29T00:30:00.000Z",
                                "isSoldOut": False,
                                "auditorium": 13,
                                "attributes": [
                                    {"code": "imaxwithlaseratamc", "name": "IMAX with Laser at AMC"},
                                    {"code": "amcclubrockers", "name": "AMC Club Rockers"},
                                ],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OfficialAmcApiProvider(
            "test-vendor-key",
            client=client,
            dead_letter_path=tmp_path / "attrs.log",
        )
        results = await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28))

    assert seen_headers == ["test-vendor-key", "test-vendor-key"]
    assert len(results) == 1
    assert results[0].showtime_id == "148392679"
    assert results[0].formats == [FormatEnum.IMAX_LASER]
    assert results[0].seating == [SeatingEnum.CLUB_ROCKER]
    assert results[0].auditorium == "Auditorium 13"
    assert results[0].starts_at_nyc == datetime(2026, 11, 28, 19, 30, tzinfo=NY_TZ)


# ---------------------------------------------------------------------------
# Group 6: Stage 2 EST/EDT Filter & Priority
# ---------------------------------------------------------------------------


def test_filter_showtimes_est_and_edt_midnight_boundaries() -> None:
    # 2026-11-28 23:30 EST == 2026-11-29T04:30:00Z (Saturday, Nov 28 in NYC)
    late_est = _make_candidate(
        showtime_id="est1",
        starts_at_utc=datetime(2026, 11, 29, 4, 30, tzinfo=timezone.utc),
    )
    # 2026-07-04 23:30 EDT == 2026-07-05T03:30:00Z (Saturday, Jul 4 in NYC)
    late_edt = _make_candidate(
        showtime_id="edt1",
        starts_at_utc=datetime(2026, 7, 5, 3, 30, tzinfo=timezone.utc),
    )

    q_nov28 = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        days_of_week=[5],  # Saturday
    )
    assert [c.showtime_id for c in filter_showtimes([late_est], q_nov28)] == ["est1"]

    q_nov29 = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 29),
        end_date=date(2026, 11, 29),
        days_of_week=[6],  # Sunday
    )
    assert filter_showtimes([late_est], q_nov29) == []

    q_jul4 = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 7, 4),
        end_date=date(2026, 7, 4),
    )
    assert [c.showtime_id for c in filter_showtimes([late_edt], q_jul4)] == ["edt1"]


def test_filter_showtimes_days_of_week_and_time_window_ny() -> None:
    sat_1930 = _make_candidate(
        showtime_id="s1930",
        starts_at_utc=datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc),  # 19:30 EST Sat
    )
    sat_1300 = _make_candidate(
        showtime_id="s1300",
        starts_at_utc=datetime(2026, 11, 28, 18, 0, tzinfo=timezone.utc),  # 13:00 EST Sat
    )
    sold_out = _make_candidate(
        showtime_id="sold",
        starts_at_utc=datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc),
        is_sold_out=True,
    )

    query = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 29),
        days_of_week=[5],
        time_window=(time(19, 0), time(23, 59)),
    )
    assert [c.showtime_id for c in filter_showtimes([sat_1930, sat_1300, sold_out], query)] == [
        "s1930"
    ]


def test_filter_showtimes_any_match_vs_strict_all() -> None:
    c_imax_rocker = _make_candidate(
        showtime_id="1",
        starts_at_utc=datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
    )
    c_laser_recliner = _make_candidate(
        showtime_id="2",
        starts_at_utc=datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    c_imax70_recliner = _make_candidate(
        showtime_id="3",
        starts_at_utc=datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_70MM],
        seating=[SeatingEnum.RECLINER],
    )
    c_std_reserved = _make_candidate(
        showtime_id="4",
        starts_at_utc=datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.STANDARD],
        seating=[SeatingEnum.RESERVED],
    )
    all_candidates = [c_imax_rocker, c_laser_recliner, c_imax70_recliner, c_std_reserved]

    any_q = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        formats=[FormatEnum.IMAX],
        seating=[SeatingEnum.RECLINER],
        filter_mode="ANY_MATCH",
    )
    assert [c.showtime_id for c in filter_showtimes(all_candidates, any_q)] == ["1", "2", "3"]

    strict_q = any_q.model_copy(update={"filter_mode": "STRICT_ALL"})
    assert [c.showtime_id for c in filter_showtimes(all_candidates, strict_q)] == ["3"]


def test_prioritize_showtimes_format_then_primetime() -> None:
    registry = load_registry()
    laser_morning = _make_candidate(
        showtime_id="l_am",
        starts_at_utc=datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc),  # 10:00 EST
        formats=[FormatEnum.LASER],
    )
    laser_prime = _make_candidate(
        showtime_id="l_pm",
        starts_at_utc=datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc),  # 19:30 EST
        formats=[FormatEnum.LASER],
    )
    imax_laser = _make_candidate(
        showtime_id="imax_l",
        starts_at_utc=datetime(2026, 11, 28, 17, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_LASER],
    )
    dolby = _make_candidate(
        showtime_id="dolby",
        starts_at_utc=datetime(2026, 11, 28, 17, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.DOLBY],
    )
    imax_70 = _make_candidate(
        showtime_id="imax_70",
        starts_at_utc=datetime(2026, 11, 28, 17, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_70MM],
    )

    ordered = prioritize_showtimes(
        [laser_morning, imax_laser, dolby, laser_prime, imax_70],
        registry,
    )
    assert [c.showtime_id for c in ordered] == [
        "imax_70",
        "dolby",
        "imax_l",
        "l_pm",
        "l_am",
    ]
    assert ordered[0].priority_score > ordered[1].priority_score > ordered[2].priority_score


# ---------------------------------------------------------------------------
# Group 7: Movie Resolver
# ---------------------------------------------------------------------------


def test_movie_resolver_rsc_extract_ignores_theatre_object() -> None:
    html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "theatre": {
                        "slug": "amc-lincoln-square-13",
                        "name": "AMC Lincoln Square 13",
                        "theatreId": 2116,
                    },
                    "movies": [
                        {
                            "name": "Disney's Hexed",
                            "slug": "disney-s-hexed-72478",
                            "movieId": 72478,
                        }
                    ],
                }
            )
            + "\n"
        ]
    )
    movies = extract_movies_from_rsc_html(html)
    assert len(movies) == 1
    assert movies[0].name == "Disney's Hexed"
    assert movies[0].slug == "disney-s-hexed-72478"
    assert movies[0].movie_id == 72478


def test_movie_resolver_matching_tiers() -> None:
    catalog = [
        MovieCandidate(name="Disney's Hexed", slug="disney-s-hexed-72478", movie_id=72478),
        MovieCandidate(name="Dune: Part Two", slug="dune-part-two-75341", movie_id=75341),
    ]
    resolver = MovieResolver()

    slug_res = resolver.resolve_from_catalog("dune-part-two-75341", catalog)
    assert slug_res.resolved is not None
    assert slug_res.resolved.match_kind == MatchKind.EXACT_SLUG
    assert slug_res.resolved.match_score == 1.0

    id_res = resolver.resolve_from_catalog("72478", catalog)
    assert id_res.resolved is not None
    assert id_res.resolved.match_kind == MatchKind.EXACT_ID

    title_res = resolver.resolve_from_catalog("disneys hexed", catalog)
    assert title_res.resolved is not None
    assert title_res.resolved.match_kind == MatchKind.EXACT_TITLE

    sub_res = resolver.resolve_from_catalog("Hexed", catalog)
    assert sub_res.resolved is not None
    assert sub_res.resolved.match_kind == MatchKind.SUBSTRING

    fuzzy_res = resolver.resolve_from_catalog("Duen Part Two", catalog)
    assert fuzzy_res.resolved is not None
    assert fuzzy_res.resolved.slug == "dune-part-two-75341"
    assert fuzzy_res.resolved.match_kind == MatchKind.FUZZY


def test_movie_resolver_ambiguity_detection() -> None:
    catalog = [
        MovieCandidate(name="Dune: Part One", slug="dune-part-one-60001", movie_id=60001),
        MovieCandidate(name="Dune: Part Two", slug="dune-part-two-75341", movie_id=75341),
    ]
    resolver = MovieResolver()
    res = resolver.resolve_from_catalog("Dune", catalog)
    assert res.resolved is not None
    assert res.is_ambiguous is True
    assert len(res.candidates) == 2


async def test_movie_resolver_api_fallback_mock_transport() -> None:
    seen_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-AMC-Vendor-Key", ""))
        return httpx.Response(
            200,
            json={
                "_embedded": {
                    "movies": [
                        {"id": 72478, "name": "Disney's Hexed", "slug": "disney-s-hexed-72478"},
                        {"id": 75341, "name": "Dune: Part Two", "slug": "dune-part-two-75341"},
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resolver = MovieResolver(amc_api_key="vendor-key-xyz", http_client=client)
        res = await resolver.resolve("Hexed")

    assert seen_headers == ["vendor-key-xyz"]
    assert res.source == "amc_api"
    assert res.resolved is not None
    assert res.resolved.slug == "disney-s-hexed-72478"


# ---------------------------------------------------------------------------
# Group 8: Iteration 2 Remediation & Coverage Tests
# ---------------------------------------------------------------------------


def test_showtime_candidate_lowercase_z_and_registry_amc_prefix() -> None:
    candidate = ShowtimeCandidate(
        showtime_id="991001",
        movie_title="Dune: Part Two",
        movie_slug="dune-part-two-75341",
        theater_slug="amc-lincoln-square-13",
        theater_name="AMC Lincoln Square 13",
        borough="Manhattan",
        starts_at_utc="2026-11-15T20:00:00z",  # type: ignore[arg-type]
    )
    assert candidate.starts_at_utc == datetime(2026, 11, 15, 20, 0, tzinfo=timezone.utc)
    assert candidate.starts_at_nyc == datetime(2026, 11, 15, 15, 0, tzinfo=NY_TZ)

    registry = load_registry()
    assert registry.get_theater("lincoln-square-13") is not None
    assert registry.get_theater("amc-lincoln-square-13") is not None
    # Exercises the else-branch (starts with "amc-") when matching unprefixed or other slugs
    assert registry.get_theater("amc-nonexistent-99") is None


def test_stage1_standard_format_supports_all_active_venues() -> None:
    registry = load_registry()
    standard_query = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        formats=[FormatEnum.STANDARD],
        filter_mode="ANY_MATCH",
    )
    surviving = filter_theaters_for_query(registry, standard_query)
    assert len(surviving) == 11

    strict_std_recliner = standard_query.model_copy(
        update={"seating": [SeatingEnum.RECLINER], "filter_mode": "STRICT_ALL"}
    )
    recliner_slugs = {t.slug for t in filter_theaters_for_query(registry, strict_std_recliner)}
    assert "amc-orpheum-7" not in recliner_slugs
    assert "amc-lincoln-square-13" in recliner_slugs


def test_attribute_mapper_none_tokens_and_imax_variants(tmp_path: Path) -> None:
    log_path = tmp_path / "attrs.log"
    res = normalize_attributes(
        [
            "IMAX",
            None,  # type: ignore[list-item]
            "  ",
            "",
            "IMAX 3D with Laser",
            "The IMAX 70mm Experience",
            "The IMAX with Laser Experience",
        ],
        context="amc-lincoln-square-13:remediation",
        dead_letter_path=log_path,
    )
    assert FormatEnum.IMAX in res.formats
    assert FormatEnum.IMAX_LASER in res.formats
    assert FormatEnum.IMAX_70MM in res.formats
    assert "3D" in res.amenities
    assert res.unrecognized == []
    assert not log_path.exists()

    laser_3d_only = normalize_attributes(["IMAX 3D with Laser"], dead_letter_path=log_path)
    assert laser_3d_only.formats == [FormatEnum.IMAX_LASER]
    assert laser_3d_only.amenities == ["3D"]

    imax_70_only = normalize_attributes(["The IMAX 70mm Experience"], dead_letter_path=log_path)
    assert imax_70_only.formats == [FormatEnum.IMAX_70MM]


def test_rsc_adjacent_rows_without_newline_and_js_hex_escape() -> None:
    # Two RSC rows concatenated without a newline separator
    chunk_a = '5:{"movies":[{"name":"Movie One","slug":"movie-one-10001","movieId":10001}]}'
    chunk_b = '6:{"movies":[{"name":"Movie Two","slug":"movie-two-20002","movieId":20002}]}'
    html_adjacent = _wrap_next_f([chunk_a, chunk_b])

    chunk_map, roots = parse_rsc_flight_stream([chunk_a + chunk_b])
    assert set(chunk_map.keys()) == {"5", "6"}
    assert len(roots) == 2

    movies = extract_movies_from_rsc_html(html_adjacent)
    assert {m.slug for m in movies} == {"movie-one-10001", "movie-two-20002"}

    # JS string literal fallback with \', \x22, and \\\\x22 (JSON-escaped backslash + x22)
    js_html = (
        "<script>self.__next_f.push([1,"
        '"4:{\\x22title\\x22:\\x22It\\\'s \\\\\\x22Fine\\\\\\x22\\x22,'
        '\\x22raw\\x22:\\x22a\\\\\\\\x22b\\x22}\\n"'
        "])</script>"
    )
    extracted = extract_next_f_chunks(js_html)
    assert len(extracted) == 1
    assert extracted[0].startswith("4:")
    parsed_inner = json.loads(extracted[0][2:])
    assert parsed_inner["title"] == 'It\'s "Fine"'
    assert parsed_inner["raw"] == r"a\x22b"

    # JS string literal with \\x22 (single escaped JS backslash + x22) must not decode as quote
    js_backslash_html = '<script>self.__next_f.push([1,"5:\\"a\\\\x22b\\""])</script>'
    assert extract_next_f_chunks(js_backslash_html) == ['5:"a\\x22b"']


def test_parse_showtimes_rsc_ref_attributes_movie_and_cyclic_safety(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    log_path = tmp_path / "attrs.log"
    html = _wrap_next_f(
        [
            '4:{"showtimes":[{"showtimeId":9200,"showDateTimeUtc":"2026-11-28T23:00:00Z",'
            '"attributes":"$5","movie":"$6","extra":"$7"}]}\n',
            '5:{"edges":[{"node":{"code":"imaxwithlaseratamc"}}]}\n',
            '6:{"name":"Ref Movie","slug":"ref-movie-55555","movieId":55555}\n',
            '7:{"next":"$8"}\n',
            '8:{"prev":"$7"}\n',
        ]
    )

    # Direct cycle check on resolve_rsc_refs
    chunk_map, _ = parse_rsc_flight_stream(extract_next_f_chunks(html))
    resolved_cycle = resolve_rsc_refs("$7", chunk_map)
    assert resolved_cycle == {"next": {"prev": "$7"}}

    showtimes = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=log_path)
    assert len(showtimes) == 1
    st = showtimes[0]
    assert st.showtime_id == "9200"
    assert st.formats == [FormatEnum.IMAX_LASER]
    assert st.movie_title == "Ref Movie"
    assert st.movie_slug == "ref-movie-55555"
    assert st.movie_id == 55555
    assert "$5" not in st.raw_attributes
    assert not log_path.exists()


def test_parse_showtimes_duplicate_merge_sold_out_status_matinee_and_slug(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "showtimes": [
                        {
                            "showtimeId": 9100,
                            "showDateTimeUtc": "2026-11-28T17:00:00Z",
                            "movieName": "Dune: Part Two",
                            "status": "Sellable",
                        },
                        {
                            "showtimeId": 9100,
                            "showDateTimeUtc": "2026-11-28T17:00:00Z",
                            "movieName": "Dune: Part Two",
                            "movieSlug": "dune-part-two-75341",
                            "movieId": 75341,
                            "status": "SoldOut",
                            "discountMatineeMessage": "Discount Matinee 20% Off",
                            "attributes": {"edges": [{"node": {"code": "dolbycinemaatamcprime"}}]},
                        },
                    ]
                }
            )
            + "\n"
        ]
    )

    showtimes = parse_showtimes_from_rsc_html(
        html, lincoln, dead_letter_path=tmp_path / "attrs.log"
    )
    assert len(showtimes) == 1
    merged = showtimes[0]
    assert merged.is_sold_out is True
    assert merged.status == "SoldOut"
    assert merged.discount_matinee_message == "Discount Matinee 20% Off"
    assert merged.movie_slug == "dune-part-two-75341"
    assert merged.movie_id == 75341
    assert merged.formats == [FormatEnum.DOLBY]


def test_detect_waf_block_allows_valid_rsc_outtakes_and_blocks_waf_pages() -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    valid_outtakes_html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "movies": [
                        {
                            "name": "Error 500: Outtakes",
                            "slug": "error-500-outtakes-99901",
                            "movieId": 99901,
                            "showtimes": [
                                {
                                    "showtimeId": 777001,
                                    "showDateTimeUtc": "2026-11-28T22:00:00Z",
                                    "attributes": {"edges": [{"node": {"code": "laser"}}]},
                                }
                            ],
                        }
                    ]
                }
            )
            + "\n"
        ]
    )
    assert detect_waf_block(valid_outtakes_html) is None
    parsed = parse_showtimes_from_rsc_html(valid_outtakes_html, lincoln)
    assert len(parsed) == 1
    assert parsed[0].movie_title == "Error 500: Outtakes"

    assert detect_waf_block("<html><body><h1>ERROR 500</h1><p>outtakes</p></body></html>") is not None
    assert detect_waf_block("<html><script>location='https://queue.amctheatres.com/'</script></html>") is not None
    assert detect_waf_block(valid_outtakes_html + "<!-- queue.amctheatres.com -->") is None
    assert detect_waf_block("<html></html>", status_code=403) is not None
    assert detect_waf_block("<html></html>", status_code=429) is not None
    assert detect_waf_block("<html></html>", status_code=503) is not None


async def test_official_amc_api_provider_error_paths_and_malformed_fields(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None
    assert lincoln.theater_id is None

    for status in (403, 429, 502):
        transport_err = httpx.MockTransport(lambda req, code=status: httpx.Response(code))
        async with httpx.AsyncClient(transport=transport_err) as client:
            provider = OfficialAmcApiProvider(
                "vendor-key", client=client, dead_letter_path=tmp_path / "attrs.log"
            )
            with pytest.raises(WAFBlockedError) as exc_info:
                await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28))
            assert exc_info.value.status_code == status

    # Missing theater match on /v2/theatres -> ShowtimeFetchError
    transport_missing = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"_embedded": {"theatres": []}})
    )
    async with httpx.AsyncClient(transport=transport_missing) as client:
        provider = OfficialAmcApiProvider(
            "vendor-key", client=client, dead_letter_path=tmp_path / "attrs.log"
        )
        with pytest.raises(ShowtimeFetchError):
            await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28))

    # Malformed movieId: "", "abc", True and auditorium: True, "" + movie_query filtering
    def malformed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/theatres":
            return httpx.Response(
                200,
                json={
                    "_embedded": {
                        "theatres": [
                            {
                                "id": 2116,
                                "slug": "amc-lincoln-square-13",
                                "name": "AMC Lincoln Square 13",
                            }
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "_embedded": {
                    "showtimes": [
                        {
                            "id": 1001,
                            "movieName": "Dune: Part Two",
                            "movieSlug": "dune-part-two-75341",
                            "movieId": "",
                            "showDateTimeUtc": "2026-11-28T23:00:00Z",
                            "auditorium": True,
                            "attributes": [{"code": "imax"}],
                        },
                        {
                            "id": 1002,
                            "movieName": "Anora",
                            "movieSlug": "anora-88001",
                            "movieId": "not-an-int",
                            "showDateTimeUtc": "2026-11-28T23:30:00Z",
                            "auditorium": "",
                            "attributes": [],
                        },
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(malformed_handler)) as client:
        provider = OfficialAmcApiProvider(
            "vendor-key", client=client, dead_letter_path=tmp_path / "attrs.log"
        )
        all_items = await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28))
        assert len(all_items) == 2
        assert all_items[0].movie_id is None
        assert all_items[0].auditorium is None
        assert all_items[1].movie_id is None
        assert all_items[1].auditorium is None

        filtered_items = await provider.fetch_theater_showtimes(
            lincoln, date(2026, 11, 28), movie_query="Dune"
        )
        assert [c.showtime_id for c in filtered_items] == ["1001"]


async def test_playwright_provider_delegation_via_browser_pool_and_rate_governor(
    tmp_path: Path,
) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    rsc_html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "movies": [
                        {
                            "name": "Dune: Part Two",
                            "slug": "dune-part-two-75341",
                            "movieId": 75341,
                            "showtimes": [
                                {
                                    "showtimeId": 888001,
                                    "status": "Sellable",
                                    "showDateTimeUtc": "2026-11-28T23:00:00Z",
                                    "attributes": {"edges": [{"node": {"code": "imax"}}]},
                                }
                            ],
                        }
                    ]
                }
            )
            + "\n"
        ]
    )

    class _FakeResp:
        def __init__(self, status: int) -> None:
            self.status = status

    class _FakePage:
        def __init__(self, status: int, html: str) -> None:
            self._status = status
            self._html = html
            self.visited_urls: list[str] = []

        async def goto(self, url: str, **kwargs: Any) -> _FakeResp:
            self.visited_urls.append(url)
            return _FakeResp(self._status)

        async def content(self) -> str:
            return self._html

    class _FakePool:
        def __init__(self, page: _FakePage) -> None:
            self._page = page

        @asynccontextmanager
        async def acquire_page(self) -> AsyncIterator[_FakePage]:
            yield self._page

    _T = TypeVar("_T")

    class _FakeGovernor:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []

        async def execute(
            self,
            theater_slug: str,
            op: Callable[[], Awaitable[_T]],
            *,
            is_seat_fetch: bool = False,
        ) -> _T:
            self.calls.append((theater_slug, is_seat_fetch))
            return await op()

    page = _FakePage(200, rsc_html)
    pool = _FakePool(page)
    governor = _FakeGovernor()
    provider = PlaywrightShowtimeProvider(
        browser_pool=pool,
        rate_governor=governor,
        dead_letter_path=tmp_path / "attrs.log",
    )
    results = await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28), movie_query="Dune")
    assert governor.calls == [("amc-lincoln-square-13", False)]
    assert page.visited_urls == [
        "https://www.amctheatres.com/movie-theatres/new-york-city/amc-lincoln-square-13/showtimes?date=2026-11-28"
    ]
    assert [c.showtime_id for c in results] == ["888001"]

    blocked_page = _FakePage(403, "<html>Forbidden</html>")
    blocked_provider = PlaywrightShowtimeProvider(
        browser_pool=_FakePool(blocked_page),
        rate_governor=_FakeGovernor(),
        dead_letter_path=tmp_path / "attrs.log",
    )
    with pytest.raises(WAFBlockedError) as exc_info:
        await blocked_provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28))
    assert exc_info.value.status_code == 403


# ---------------------------------------------------------------------------
# Group 9: Iteration 3 Remediation Tests
# ---------------------------------------------------------------------------


def test_rsc_string_chunks_and_adjacent_string_dict_rows() -> None:
    chunks = [
        '1:I["(app)/page.tsx",["chunk-1"],""]\n',
        '2:HL["/_next/static/css/app.css","style"]\n',
        "3:T12,plain text\n",
        'e:E{"message":"rsc error"}\n',
        'd:D{"debug":true}\n',
        '5:"$11"\n',
        'a:"Ref Title"\n',
        'b:"ref-title-77777"\n',
    ]
    chunk_map, roots = parse_rsc_flight_stream(chunks)
    assert set(chunk_map.keys()) == {"5", "a", "b"}
    assert chunk_map["5"] == "$11"
    assert chunk_map["a"] == "Ref Title"
    assert chunk_map["b"] == "ref-title-77777"
    assert len(roots) == 3

    # Adjacent string + dict rows without newline separator
    adj_map, adj_roots = parse_rsc_flight_stream(['5:"$11"6:{"a":1}'])
    assert adj_map == {"5": "$11", "6": {"a": 1}}
    assert adj_roots == ["$11", {"a": 1}]


def test_parse_showtimes_nested_string_ref_chain_and_safe_int_context(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    log_path = tmp_path / "attrs.log"
    html = _wrap_next_f(
        [
            '4:{"showtimes":[{"showtimeId":9201,"showDateTimeUtc":"2026-11-28T23:00:00Z",'
            '"attributes":"$5","movie":"$6"}]}\n',
            '5:"$11"\n',
            '11:{"edges":[{"node":{"code":"imaxwithlaseratamc"}},{"node":"$12"}]}\n',
            '12:{"code":"reclinerseating"}\n',
            '6:"$13"\n',
            '13:{"name":"Nested Ref Movie","slug":"nested-ref-movie-55555","movieId":55555}\n',
        ]
    )

    showtimes = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=log_path)
    assert len(showtimes) == 1
    st = showtimes[0]
    assert st.showtime_id == "9201"
    assert st.movie_title == "Nested Ref Movie"
    assert st.movie_slug == "nested-ref-movie-55555"
    assert st.movie_id == 55555
    assert st.formats == [FormatEnum.IMAX_LASER]
    assert st.seating == [SeatingEnum.RECLINER]
    assert not log_path.exists()

    # Outer movie-context invalid movieId ("bad-id") safely falls back to movies_by_slug or None,
    # and cyclic movie $ref terminates safely.
    cyclic_html = _wrap_next_f(
        [
            '1:{"movies":[{"name":"Context Movie","slug":"context-movie-44444","movieId":"bad-id",'
            '"showtimes":[{"showtimeId":9202,"showDateTimeUtc":"2026-11-28T23:30:00Z","movie":"$2"}]}]}\n',
            '2:"$3"\n',
            '3:"$2"\n',
        ]
    )
    cyclic_showtimes = parse_showtimes_from_rsc_html(
        cyclic_html, lincoln, dead_letter_path=log_path
    )
    assert len(cyclic_showtimes) == 1
    assert cyclic_showtimes[0].movie_title == "Context Movie"
    assert cyclic_showtimes[0].movie_slug == "context-movie-44444"
    assert cyclic_showtimes[0].movie_id == 44444
    assert not log_path.exists()


def test_extract_movies_from_rsc_html_ref_fields_and_cyclic_safety() -> None:
    html = _wrap_next_f(
        [
            '4:{"movies":[{"name":"$a","slug":"$b","movieId":77777,"extra":"$7"},'
            '{"name":"$c","slug":"$d","movieId":88888}]}\n',
            'a:"Ref Title"\n',
            'b:"ref-title-77777"\n',
            '7:{"next":"$8"}\n',
            '8:{"prev":"$7"}\n',
            'c:"$d"\n',
            'd:"$c"\n',
        ]
    )

    movies = extract_movies_from_rsc_html(html)
    assert len(movies) == 1
    assert movies[0].name == "Ref Title"
    assert movies[0].slug == "ref-title-77777"
    assert movies[0].movie_id == 77777


def test_parse_showtimes_rsc_boolean_is_sold_out_without_status(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    log_path = tmp_path / "attrs.log"
    html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "showtimes": [
                        {
                            "showtimeId": 9801,
                            "showDateTimeUtc": "2026-11-28T23:00:00Z",
                            "movieName": "Dune: Part Two",
                            "isSoldOut": True,
                        },
                        {
                            "showtimeId": 9802,
                            "showDateTimeUtc": "2026-11-28T23:30:00Z",
                            "movieName": "Dune: Part Two",
                            "isSoldOut": False,
                        },
                    ]
                }
            )
            + "\n"
        ]
    )

    showtimes = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=log_path)
    by_id = {s.showtime_id: s for s in showtimes}
    assert by_id["9801"].is_sold_out is True
    assert by_id["9801"].status is None
    assert by_id["9802"].is_sold_out is False
    assert by_id["9802"].status is None
    assert not log_path.exists()


# ---------------------------------------------------------------------------
# Group 10: Iteration 4 Remediation Regression Tests
# ---------------------------------------------------------------------------


def test_parse_showtimes_skips_null_empty_malformed_showtime_nodes(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    log_path = tmp_path / "attrs.log"
    html = _wrap_next_f(
        [
            "4:"
            + json.dumps(
                {
                    "movies": [
                        {
                            "name": "Dune: Part Two",
                            "slug": "dune-part-two-75341",
                            "movieId": 75341,
                            "showtimes": [
                                {"showtimeId": "", "showDateTimeUtc": "2026-11-28T23:00:00Z"},
                                {"showtimeId": "   ", "showDateTimeUtc": "2026-11-28T23:00:00Z"},
                                {"showtimeId": None, "showDateTimeUtc": "2026-11-28T23:00:00Z"},
                                {"showtimeId": True, "showDateTimeUtc": "2026-11-28T23:00:00Z"},
                                {"showtimeId": 123, "showDateTimeUtc": None},
                                {"showtimeId": 124, "showDateTimeUtc": "not-a-timestamp"},
                                {
                                    "showtimeId": 777,
                                    "showDateTimeUtc": "2026-11-28T23:00:00Z",
                                    "attributes": [{"code": "imaxwithlaseratamc"}],
                                },
                            ],
                        }
                    ]
                }
            )
            + "\n"
        ]
    )

    showtimes = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=log_path)
    assert [s.showtime_id for s in showtimes] == ["777"]
    assert showtimes[0].booking_url == "https://www.amctheatres.com/showtimes/777/seats"
    assert not log_path.exists()


def test_parse_showtimes_rsc_ref_sanitization_and_context_preservation(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    log_path = tmp_path / "attrs.log"
    cyclic_html = _wrap_next_f(
        [
            '4:{"movies":[{"name":"$a","slug":"$b","movieId":88888,'
            '"showtimes":[{"showtimeId":555,"showDateTimeUtc":"2026-11-28T23:00:00Z"}]}]}\n',
            'a:"$b"\n',
            'b:"$a"\n',
        ]
    )
    cyclic_st = parse_showtimes_from_rsc_html(cyclic_html, lincoln, dead_letter_path=log_path)
    assert len(cyclic_st) == 1
    assert cyclic_st[0].showtime_id == "555"
    assert cyclic_st[0].movie_title == "Unknown Movie"
    assert cyclic_st[0].movie_slug == "unknown-movie"

    # Partial unresolved $ref inside nested movie / node fields must not overwrite valid context
    partial_html = _wrap_next_f(
        [
            '1:{"movies":[{"name":"Context Movie","slug":"context-movie-55555","movieId":55555,'
            '"auditorium":7,"showtimes":[{'
            '"showtimeId":9302,"showDateTimeUtc":"2026-11-28T23:00:00Z",'
            '"movie":{"name":"$99","slug":"$98"},'
            '"movieName":"$99","movieSlug":"$98","auditorium":"$97",'
            '"discountMatineeMessage":"$96"'
            "}]}]}\n"
        ]
    )
    partial_st = parse_showtimes_from_rsc_html(partial_html, lincoln, dead_letter_path=log_path)
    assert len(partial_st) == 1
    assert partial_st[0].movie_title == "Context Movie"
    assert partial_st[0].movie_slug == "context-movie-55555"
    assert partial_st[0].movie_id == 55555
    assert partial_st[0].auditorium == "Auditorium 7"
    assert partial_st[0].discount_matinee_message is None
    assert not log_path.exists()


def test_rsc_primitive_chunks_strict_is_sold_out_and_duplicate_merge(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    chunk_map, _ = parse_rsc_flight_stream(
        [
            '1:I["(app)/page.tsx",["chunk-1"],""]\n',
            "2:trueStory\n",
            "5:null\n",
            "6:false\n",
            "7:12345\n",
            "8:-1.5\n",
            '9:{"movieId":"$7","isSoldOut":"$6","extra":"$5"}\n',
        ]
    )
    assert "1" not in chunk_map
    assert "2" not in chunk_map
    assert chunk_map["5"] is None
    assert chunk_map["6"] is False
    assert chunk_map["7"] == 12345
    assert chunk_map["8"] == -1.5

    log_path = tmp_path / "attrs.log"
    html = _wrap_next_f(
        [
            "5:null\n",
            "6:false\n",
            "7:12345\n",
            '1:{"movies":[{"name":"Dune: Part Two","slug":"dune-part-two-12345","showtimes":['
            '{"showtimeId":9501,"showDateTimeUtc":"2026-11-28T20:00:00Z","movieId":"$7","isSoldOut":"$6"},'
            '{"showtimeId":9502,"showDateTimeUtc":"2026-11-28T21:00:00Z","isSoldOut":"false"},'
            '{"showtimeId":9503,"showDateTimeUtc":"2026-11-28T22:00:00Z","isSoldOut":"TRUE"},'
            '{"showtimeId":9601,"showDateTimeUtc":"2026-11-28T23:00:00Z","isSoldOut":true},'
            '{"showtimeId":9601,"showDateTimeUtc":"2026-11-28T23:00:00Z","isSoldOut":false,"status":"Sellable"},'
            '{"showtimeId":9602,"showDateTimeUtc":"2026-11-28T23:30:00Z","isSoldOut":false,"status":"Sellable"},'
            '{"showtimeId":9602,"showDateTimeUtc":"2026-11-28T23:30:00Z","isSoldOut":true}'
            "]}]}\n",
        ]
    )
    showtimes = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=log_path)
    by_id = {s.showtime_id: s for s in showtimes}

    assert by_id["9501"].is_sold_out is False
    assert by_id["9501"].movie_id == 12345
    assert by_id["9502"].is_sold_out is False
    assert by_id["9503"].is_sold_out is True

    # Duplicate merge: Sellable must never contradict is_sold_out=True regardless of node order
    assert by_id["9601"].is_sold_out is True
    assert by_id["9601"].status is None
    assert by_id["9602"].is_sold_out is True
    assert by_id["9602"].status is None
    assert not log_path.exists()


def test_stage2_strict_all_multi_format_and_multi_seating_alignment() -> None:
    s1 = _make_candidate(
        showtime_id="s1",
        starts_at_utc=datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_LASER],
        seating=[SeatingEnum.RESERVED],
    )
    s2 = _make_candidate(
        showtime_id="s2",
        starts_at_utc=datetime(2026, 11, 28, 22, 30, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER, FormatEnum.REALD_3D],
        seating=[SeatingEnum.RECLINER],
    )
    s3 = _make_candidate(
        showtime_id="s3",
        starts_at_utc=datetime(2026, 11, 28, 23, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_LASER, FormatEnum.REALD_3D],
        seating=[SeatingEnum.RECLINER, SeatingEnum.RESERVED],
    )

    q_multi_fmt = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        formats=[FormatEnum.IMAX, FormatEnum.REALD_3D],
        filter_mode="STRICT_ALL",
    )
    assert [c.showtime_id for c in filter_showtimes([s1, s2, s3], q_multi_fmt)] == ["s3"]

    q_multi_seat = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        seating=[SeatingEnum.RECLINER, SeatingEnum.RESERVED],
        filter_mode="STRICT_ALL",
    )
    assert [c.showtime_id for c in filter_showtimes([s1, s2, s3], q_multi_seat)] == ["s3"]

    q_both = ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 11, 28),
        end_date=date(2026, 11, 28),
        formats=[FormatEnum.IMAX, FormatEnum.REALD_3D],
        seating=[SeatingEnum.RECLINER, SeatingEnum.RESERVED],
        filter_mode="STRICT_ALL",
    )
    assert [c.showtime_id for c in filter_showtimes([s1, s2, s3], q_both)] == ["s3"]


async def test_unicode_isdigit_safety_and_empty_slug_guard(tmp_path: Path) -> None:
    cand = MovieCandidate(name="Dune", slug="dune-12345", movie_id=12345)
    score_uni, kind_uni = score_movie_match("²", cand)
    assert score_uni == 0.0
    assert kind_uni == MatchKind.FUZZY

    empty_slug_cand = MovieCandidate(name="Dune", slug="")
    score_empty, kind_empty = score_movie_match("", empty_slug_cand)
    assert kind_empty != MatchKind.EXACT_SLUG
    assert score_empty == 0.0

    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/theatres":
            return httpx.Response(
                200,
                json={
                    "_embedded": {
                        "theatres": [
                            {
                                "id": 2116,
                                "slug": "amc-lincoln-square-13",
                                "name": "AMC Lincoln Square 13",
                            }
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "_embedded": {
                    "showtimes": [
                        {
                            "id": 2001,
                            "movieName": "Dune",
                            "movieSlug": "dune-12345",
                            "showDateTimeUtc": "2026-11-28T23:00:00Z",
                            "auditorium": "²",
                            "attributes": [],
                        },
                        {
                            "id": 2002,
                            "movieName": "Dune",
                            "movieSlug": "dune-12345",
                            "showDateTimeUtc": "2026-11-28T23:30:00Z",
                            "auditorium": "7",
                            "attributes": [],
                        },
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OfficialAmcApiProvider(
            "vendor-key", client=client, dead_letter_path=tmp_path / "attrs.log"
        )
        items = await provider.fetch_theater_showtimes(lincoln, date(2026, 11, 28))
        assert [c.auditorium for c in items] == ["²", "Auditorium 7"]


def test_load_settings_invalid_uid_traceback_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALLOWED_TELEGRAM_USER_ID", raising=False)
    (tmp_path / ".env.txt").write_text(
        "ALLOWED_TELEGRAM_USER_ID=super_secret_bad_uid_999\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        load_settings(tmp_path)

    assert str(exc_info.value) == "ALLOWED_TELEGRAM_USER_ID must be a valid integer"
    assert exc_info.value.__cause__ is None
    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert "super_secret_bad_uid_999" not in formatted_tb


def test_parse_showtimes_from_live_nextjs_react_tree_rsc(tmp_path: Path) -> None:
    registry = load_registry()
    lincoln = registry.get_theater("amc-lincoln-square-13")
    assert lincoln is not None

    flight = [
        "1:" + json.dumps([
            {
                "name": "Violent Night 2",
                "slug": "violent-night-2-77282",
                "movieId": 77282,
            }
        ]),
        "2:" + json.dumps([
            "$",
            "ul",
            None,
            {
                "id": "violent-night-2-77282-amc-lincoln-square-13-dolbycinemaatamcprime-0-attributes",
                "children": [
                    ["$", "li", None, {"children": "AMC Signature Recliners"}],
                    ["$", "li", None, {"children": "Reserved Seating"}],
                ],
            },
        ]),
        "3:" + json.dumps([
            "$",
            "li",
            "violent-night-2-77282-amc-lincoln-square-13-dolbycinemaatamcprime-reclinerseating-reservedseating",
            {
                "role": "listitem",
                "aria-label": "Dolby Cinema at AMC Showtimes",
                "children": [
                    "$",
                    "$L178",
                    None,
                    {
                        "showtime": {
                            "showtimeId": 149203252,
                            "status": "Sellable",
                            "showDateTimeUtc": "2026-12-07T02:15:00.000Z",
                        },
                        "aria-describedby": (
                            "violent-night-2-77282 "
                            "violent-night-2-77282-amc-lincoln-square-13 "
                            "violent-night-2-77282-amc-lincoln-square-13-dolbycinemaatamcprime "
                            "violent-night-2-77282-amc-lincoln-square-13-dolbycinemaatamcprime-0 "
                            "violent-night-2-77282-amc-lincoln-square-13-dolbycinemaatamcprime-0-attributes"
                        ),
                    },
                ],
            },
        ]),
    ]
    html = _wrap_next_f([line + "\n" for line in flight])
    dead_log = tmp_path / "attributes.log"
    cands = parse_showtimes_from_rsc_html(html, lincoln, dead_letter_path=dead_log)

    assert len(cands) == 1
    c = cands[0]
    assert c.showtime_id == "149203252"
    assert c.movie_title == "Violent Night 2"
    assert c.movie_slug == "violent-night-2-77282"
    assert c.movie_id == 77282
    assert c.formats == [FormatEnum.DOLBY]
    assert set(c.seating) == {SeatingEnum.RECLINER, SeatingEnum.RESERVED}
    assert not dead_log.exists()
