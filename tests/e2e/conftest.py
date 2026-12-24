"""Shared opaque-box E2E fixtures, factories, stubs, and harnesses (Tiers 1-4).

All `src.*` imports are strictly guarded under `if TYPE_CHECKING:` and resolved
lazily inside fixture/factory bodies so this module loads cleanly regardless of
parallel M1-M5 landing order.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
import html
import inspect
import json
import math
from pathlib import Path
import re
import shlex
import tempfile
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

if TYPE_CHECKING:
    from src.app.cache_store import CacheStore
    from src.config import Settings
    from src.models.schemas import (
        FormatEnum,
        NYCRegistry,
        SeatMapPayload,
        SeatingEnum,
        ShowtimeCandidate,
        TheaterCapability,
    )

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
NY_TZ = ZoneInfo("America/New_York")

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


# ---------------------------------------------------------------------------
# Path & Registry Helpers
# ---------------------------------------------------------------------------


def resolve_registry_path() -> Path:
    """Resolve `nyc_registry.json` from `src/discovery/` or repo root fallback."""
    migrated = REPO_ROOT / "src" / "discovery" / "nyc_registry.json"
    if migrated.is_file():
        return migrated
    root_fallback = REPO_ROOT / "nyc_registry.json"
    if root_fallback.is_file():
        return root_fallback
    raise FileNotFoundError(
        f"nyc_registry.json not found at {migrated} or {root_fallback}"
    )


def _load_registry_dict() -> dict[str, Any]:
    return json.loads(resolve_registry_path().read_text(encoding="utf-8"))


def _lookup_theater_meta(theater_slug: str) -> tuple[str, str]:
    """Return `(theater_name, borough)` for `theater_slug` from nyc_registry.json."""
    target = theater_slug.strip().casefold()
    unprefixed = target[4:] if target.startswith("amc-") else target
    try:
        reg = _load_registry_dict()
        for entry in reg.get("theaters", []):
            slug = str(entry.get("slug", "")).strip().casefold()
            slug_unprefixed = slug[4:] if slug.startswith("amc-") else slug
            if slug == target or slug_unprefixed == unprefixed:
                return (
                    str(entry.get("name") or theater_slug),
                    str(entry.get("borough") or "Manhattan"),
                )
    except FileNotFoundError:
        pass
    return (theater_slug.replace("-", " ").title(), "Manhattan")


# ---------------------------------------------------------------------------
# Fixtures #1-#3: Isolated Settings, NYC Registry, SQLite CacheStore
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Build deterministic Settings rooted in `tmp_path` without reading `.env.txt`."""
    from src.config import Settings

    data_dir = tmp_path / "data"
    dead_letter_dir = data_dir / "dead_letter"
    browser_profile_dir = data_dir / "browser_profile"
    db_path = data_dir / "cache.db"
    registry_path = resolve_registry_path()

    data_dir.mkdir(parents=True, exist_ok=True)
    dead_letter_dir.mkdir(parents=True, exist_ok=True)
    browser_profile_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("ALLOWED_TELEGRAM_USER_ID", "123456789")
    monkeypatch.delenv("AMC_API_KEY", raising=False)
    monkeypatch.delenv("PROXY_URL", raising=False)
    monkeypatch.delenv("AMC_HEADLESS", raising=False)
    monkeypatch.setenv("AMC_DB_PATH", str(db_path))
    monkeypatch.setenv("AMC_DEAD_LETTER_DIR", str(dead_letter_dir))
    monkeypatch.setenv("AMC_BROWSER_PROFILE_DIR", str(browser_profile_dir))
    monkeypatch.setenv("AMC_REGISTRY_PATH", str(registry_path))

    settings = Settings(
        base_dir=tmp_path,
        telegram_bot_token="test-token",
        allowed_telegram_user_id=123456789,
        amc_api_key=None,
        proxy_url=None,
        db_path=db_path,
        dead_letter_dir=dead_letter_dir,
        browser_profile_dir=browser_profile_dir,
        registry_path=registry_path,
    )
    ensure_dirs = getattr(settings, "ensure_runtime_dirs", None)
    if callable(ensure_dirs):
        ensure_dirs()
    return settings


@pytest.fixture
def nyc_registry_data() -> dict[str, Any]:
    """Return a fresh parsed dictionary from `nyc_registry.json`."""
    return _load_registry_dict()


@pytest.fixture
def registry(nyc_registry_data: dict[str, Any]) -> NYCRegistry:
    """Load and validate all 11 NYC venues into an `NYCRegistry` instance."""
    reg_cls: Any = None
    load_fn: Any = None

    try:
        from src.discovery.registry import load_registry as _load_reg

        load_fn = _load_reg
    except ImportError:
        pass

    try:
        from src.models.schemas import NYCRegistry as _NYCRegistry

        reg_cls = _NYCRegistry
    except ImportError:
        from src.discovery.registry import NYCRegistry as _NYCRegistry  # type: ignore[no-redef]

        reg_cls = _NYCRegistry

    if callable(load_fn):
        return load_fn(resolve_registry_path())
    if reg_cls is not None and hasattr(reg_cls, "model_validate"):
        return reg_cls.model_validate(nyc_registry_data)
    for method_name in ("from_file", "load"):
        method = getattr(reg_cls, method_name, None)
        if callable(method):
            return method(resolve_registry_path())
    return reg_cls(**nyc_registry_data)


@pytest.fixture
def cache_store(isolated_settings: Settings) -> Iterator[CacheStore]:
    """Yield an initialized SQLite `CacheStore` inside `tmp_path` and close on teardown."""
    from src.app.cache_store import CacheStore

    store = CacheStore(isolated_settings.db_path)
    try:
        yield store
    finally:
        close_fn = getattr(store, "close", None)
        if callable(close_fn):
            close_fn()


# ---------------------------------------------------------------------------
# Fixture/Factory #4: Raw AMC Payloads, SeatMapPayload, Archetypes, RSC/DOM
# ---------------------------------------------------------------------------


def amc_row_labels(count: int, *, skip_i: bool = True) -> list[str]:
    """Generate AMC row labels front-to-back (`A..H, J..Z, AA..`), skipping `I` by default."""
    if count < 0:
        raise ValueError("count must be >= 0")
    labels: list[str] = []
    idx = 0
    while len(labels) < count:
        letter_idx = idx
        chars: list[str] = []
        while True:
            chars.append(chr(ord("A") + (letter_idx % 26)))
            letter_idx = letter_idx // 26 - 1
            if letter_idx < 0:
                break
        label = "".join(reversed(chars))
        idx += 1
        if skip_i and label == "I":
            continue
        labels.append(label)
    return labels


ARCHETYPE_SPECS: dict[str, dict[str, Any]] = {
    "lincoln_square_imax": {
        "showtime_id": "148392677",
        "theatre_slug": "amc-lincoln-square-13",
        "theatre_name": "AMC Lincoln Square 13",
        "auditorium": "IMAX Auditorium 13",
        "attributes": ["imaxwithlaseratamc", "amcclubrockers", "reservedseating"],
        "rows": 12,
        "columns": 42,
        "skip_i": True,
        "rtl": True,
        "aisle_cols": (10, 31),
        "gap_rows": (),
        "row_spans": {0: (4, 38), 1: (2, 40)},
        "not_a_seat_coords": (),
        "loveseat_pairs": (),
        "wheelchair_coords": ((0, 12), (0, 13), (0, 14), (0, 15)),
        "companion_coords": ((0, 16), (0, 17)),
    },
    "dolby_split_level": {
        "showtime_id": "148932069",
        "theatre_slug": "amc-lincoln-square-13",
        "theatre_name": "AMC Lincoln Square 13",
        "auditorium": "Dolby Cinema 2",
        "attributes": ["dolbycinemaatamcprime", "reclinerseating", "reservedseating"],
        "rows": 16,
        "columns": 28,
        "skip_i": True,
        "rtl": True,
        "aisle_cols": (4, 23),
        "gap_rows": (4, 10, 11),
        "row_spans": {},
        "not_a_seat_coords": tuple((15, c) for c in range(9, 19)),
        "loveseat_pairs": tuple(
            (r, c)
            for r in (6, 7, 8, 9, 12, 13, 14)
            for c in range(5, 22, 2)
        ),
        "wheelchair_coords": ((5, 6), (5, 7)),
        "companion_coords": ((5, 8), (5, 9)),
    },
    "standard_stadium_laser": {
        "showtime_id": "148511204",
        "theatre_slug": "amc-orpheum-7",
        "theatre_name": "AMC Orpheum 7",
        "auditorium": "Auditorium 3",
        "attributes": ["opencaption", "amcclubrockers", "laseratamc", "reservedseating"],
        "rows": 14,
        "columns": 11,
        "skip_i": True,
        "rtl": True,
        "aisle_cols": (),
        "gap_rows": (8, 12),
        "row_spans": {7: (1, 5), 9: (0, 6), 10: (0, 6), 11: (1, 6), 13: (0, 4)},
        "not_a_seat_coords": (),
        "loveseat_pairs": (),
        "wheelchair_coords": ((7, 2), (7, 3), (11, 1)),
        "companion_coords": ((6, 0), (6, 10), (7, 1), (7, 4), (11, 2)),
    },
    "small_recliner": {
        "showtime_id": "147786507",
        "theatre_slug": "amc-84th-street-6",
        "theatre_name": "AMC 84th Street 6",
        "auditorium": "Auditorium 4",
        "attributes": ["reald3d", "reclinerseating", "laseratamc", "reservedseating"],
        "rows": 9,
        "columns": 18,
        "skip_i": True,
        "rtl": True,
        "aisle_cols": (),
        "gap_rows": (),
        "row_spans": {0: (2, 16), 8: (0, 17)},
        "not_a_seat_coords": (),
        "loveseat_pairs": tuple(
            [(0, c) for c in range(2, 16, 2)]
            + [(r, c) for r in range(1, 8) for c in range(0, 18, 2)]
            + [(8, 14)]
        ),
        "wheelchair_coords": ((8, 2), (8, 3), (8, 6), (8, 7), (8, 10), (8, 11)),
        "companion_coords": ((8, 1), (8, 4), (8, 5), (8, 8), (8, 9), (8, 12), (8, 13)),
    },
}


def _apply_sold_mutations_to_seats(
    seats: list[dict[str, Any]],
    sold_seats: Sequence[str | tuple[int, int]],
    unavailable_coords: Sequence[tuple[int, int]],
) -> None:
    """Apply sold/unavailable mutations using seat names or 0-based `(row, col)` coordinates.

    Tuple coordinates in `sold_seats` and `unavailable_coords` are always interpreted as
    0-based offsets relative to the layout's coordinate base (`min_row`, `min_col`).
    """
    if not seats:
        return
    min_row = min(int(s["row"]) for s in seats)
    min_col = min(int(s["column"]) for s in seats)
    sold_names = {s for s in sold_seats if isinstance(s, str)}
    sold_coords = {
        (int(s[0]) + min_row, int(s[1]) + min_col)
        for s in sold_seats
        if isinstance(s, tuple)
    }
    unavail_set = {(int(c[0]) + min_row, int(c[1]) + min_col) for c in unavailable_coords}
    for seat in seats:
        if seat.get("type") == "NotASeat":
            continue
        coord = (int(seat["row"]), int(seat["column"]))
        name = str(seat.get("name", ""))
        if name in sold_names or coord in sold_coords:
            seat["available"] = False
            seat["shouldDisplay"] = True
        elif coord in unavail_set:
            seat["available"] = False
            seat["shouldDisplay"] = False


def make_raw_amc_payload(
    *,
    archetype: Literal[
        "lincoln_square_imax",
        "dolby_split_level",
        "standard_stadium_laser",
        "small_recliner",
    ]
    | None = None,
    showtime_id: str | int | None = None,
    theatre_slug: str | None = None,
    theatre_name: str | None = None,
    auditorium: str | None = None,
    attributes: Sequence[str] | None = None,
    rows: int | None = None,
    columns: int | None = None,
    row_labels: Sequence[str] | None = None,
    skip_i: bool | None = None,
    aisle_cols: Sequence[int] | None = None,
    gap_rows: Sequence[int] | None = None,
    row_spans: Mapping[int, tuple[int, int]] | None = None,
    not_a_seat_coords: Sequence[tuple[int, int]] | None = None,
    loveseat_pairs: Sequence[tuple[int, int]] | None = None,
    wheelchair_coords: Sequence[tuple[int, int]] | None = None,
    companion_coords: Sequence[tuple[int, int]] | None = None,
    sold_seats: Sequence[str | tuple[int, int]] = (),
    unavailable_coords: Sequence[tuple[int, int]] = (),
    rtl: bool | None = None,
    seat_tier: str = "Regular",
    index_base: int | None = None,
    prefer_fixture: bool = True,
    as_rsc_envelope: bool = False,
    source: Literal["rsc", "xhr", "dom_fallback", "fixture"] | None = None,
) -> dict[str, Any]:
    """Build a raw AMC seat-map dict or RSC envelope with realistic room geometry.

    All coordinate parameters (`sold_seats` tuples, `unavailable_coords`, `aisle_cols`,
    `gap_rows`, `row_spans`, `not_a_seat_coords`, `loveseat_pairs`, `wheelchair_coords`,
    `companion_coords`) use 0-based `(row, col)` grid coordinates regardless of whether
    the underlying fixture or `index_base` is 0-based or 1-based.

    When `source` is `None`, fixture-backed payloads default to `"fixture"` and synthetic
    payloads default to `"rsc"`. An explicit `source` value is always preserved.
    """
    spec: dict[str, Any] = {}
    if archetype is not None:
        if archetype not in ARCHETYPE_SPECS:
            raise ValueError(f"Unknown room archetype: {archetype!r}")
        spec = ARCHETYPE_SPECS[archetype]

    has_geometry_override = any(
        val is not None
        for val in (
            rows,
            columns,
            row_labels,
            skip_i,
            aisle_cols,
            gap_rows,
            row_spans,
            not_a_seat_coords,
            loveseat_pairs,
            wheelchair_coords,
            companion_coords,
            rtl,
            index_base,
        )
    )

    resolved_sid = str(
        showtime_id if showtime_id is not None else spec.get("showtime_id", "148392677")
    )
    resolved_slug = theatre_slug or spec.get("theatre_slug", "amc-lincoln-square-13")
    reg_name, _ = _lookup_theater_meta(resolved_slug)
    resolved_name = theatre_name or spec.get("theatre_name") or reg_name
    resolved_auditorium = auditorium or spec.get("auditorium", "Auditorium 1")
    resolved_attrs = (
        list(attributes)
        if attributes is not None
        else list(spec.get("attributes", ["laseratamc", "reservedseating"]))
    )

    # Attempt real anonymized fixture load when present and geometry was not overridden
    if archetype is not None and prefer_fixture and not has_geometry_override:
        fixture_path = FIXTURES_DIR / f"{archetype}.json"
        if fixture_path.is_file():
            loaded = json.loads(fixture_path.read_text(encoding="utf-8"))
            if "showtime" in loaded and isinstance(loaded["showtime"], dict):
                st_node = dict(loaded["showtime"])
                layout = dict(st_node["seatingLayout"])
                seats = [dict(s) for s in layout.get("seats", [])]
                _apply_sold_mutations_to_seats(seats, sold_seats, unavailable_coords)
                layout["seats"] = seats
                st_node["seatingLayout"] = layout
                st_node["showtimeId"] = (
                    int(resolved_sid) if resolved_sid.isdigit() else resolved_sid
                )
                if theatre_slug is not None or theatre_name is not None:
                    st_node["theatre"] = {
                        "name": resolved_name,
                        "slug": resolved_slug,
                    }
                if auditorium is not None:
                    st_node["auditorium"] = resolved_auditorium
                if attributes is not None:
                    st_node["attributes"] = {
                        "edges": [{"node": {"code": a}} for a in resolved_attrs]
                    }
                if as_rsc_envelope:
                    return {"showtime": st_node}
                th_obj = st_node.get("theatre") or {}
                attr_edges = (st_node.get("attributes") or {}).get("edges") or []
                extracted_attrs = [
                    edge.get("node", {}).get("code", "")
                    for edge in attr_edges
                    if isinstance(edge, dict) and edge.get("node", {}).get("code")
                ]
                return {
                    "showtime_id": resolved_sid,
                    "theatre_slug": th_obj.get("slug") or resolved_slug,
                    "theatre_name": th_obj.get("name") or resolved_name,
                    "auditorium": st_node.get("auditorium") or resolved_auditorium,
                    "attributes": extracted_attrs or resolved_attrs,
                    "source": source if source is not None else "fixture",
                    "seatingLayout": layout,
                }
            if "seatingLayout" in loaded and isinstance(loaded["seatingLayout"], dict):
                layout = dict(loaded["seatingLayout"])
                seats = [dict(s) for s in layout.get("seats", [])]
                _apply_sold_mutations_to_seats(seats, sold_seats, unavailable_coords)
                layout["seats"] = seats
                payload = {
                    "showtime_id": resolved_sid,
                    "theatre_slug": (
                        theatre_slug
                        or loaded.get("theatre_slug")
                        or resolved_slug
                    ),
                    "theatre_name": (
                        theatre_name
                        or loaded.get("theatre_name")
                        or resolved_name
                    ),
                    "auditorium": auditorium or loaded.get("auditorium") or resolved_auditorium,
                    "attributes": (
                        list(attributes)
                        if attributes is not None
                        else list(loaded.get("attributes") or resolved_attrs)
                    ),
                    "source": source if source is not None else "fixture",
                    "seatingLayout": layout,
                }
                if as_rsc_envelope:
                    return {
                        "showtime": {
                            "showtimeId": (
                                int(resolved_sid) if resolved_sid.isdigit() else resolved_sid
                            ),
                            "seatingLayout": layout,
                            "theatre": {
                                "name": payload["theatre_name"],
                                "slug": payload["theatre_slug"],
                            },
                            "attributes": {
                                "edges": [
                                    {"node": {"code": a}} for a in payload["attributes"]
                                ]
                            },
                            "showtimeHeaderInfoAttributes": {"edges": []},
                            "auditorium": payload["auditorium"],
                        }
                    }
                return payload

    # Deterministic synthetic payload synthesis
    resolved_rows = rows if rows is not None else int(spec.get("rows", 8))
    resolved_cols = columns if columns is not None else int(spec.get("columns", 12))
    resolved_skip_i = skip_i if skip_i is not None else bool(spec.get("skip_i", True))
    resolved_rtl = rtl if rtl is not None else bool(spec.get("rtl", False))
    resolved_base = index_base if index_base is not None else 0

    aisle_set = set(aisle_cols if aisle_cols is not None else spec.get("aisle_cols", ()))
    gap_row_set = set(gap_rows if gap_rows is not None else spec.get("gap_rows", ()))
    span_map: dict[int, tuple[int, int]] = dict(
        row_spans if row_spans is not None else spec.get("row_spans", {})
    )
    not_seat_set = {
        tuple(c)
        for c in (
            not_a_seat_coords
            if not_a_seat_coords is not None
            else spec.get("not_a_seat_coords", ())
        )
    }
    loveseat_left_set = {
        tuple(c)
        for c in (
            loveseat_pairs
            if loveseat_pairs is not None
            else spec.get("loveseat_pairs", ())
        )
    }
    wheelchair_set = {
        tuple(c)
        for c in (
            wheelchair_coords
            if wheelchair_coords is not None
            else spec.get("wheelchair_coords", ())
        )
    }
    companion_set = {
        tuple(c)
        for c in (
            companion_coords
            if companion_coords is not None
            else spec.get("companion_coords", ())
        )
    }

    sold_names = {s for s in sold_seats if isinstance(s, str)}
    sold_coord_set = {tuple(s) for s in sold_seats if isinstance(s, tuple)}
    unavail_coord_set = {tuple(c) for c in unavailable_coords}

    active_rows = [r for r in range(resolved_rows) if r not in gap_row_set]
    if row_labels is not None:
        labels_list = list(row_labels)
        if len(labels_list) == len(active_rows):
            row_label_map = {r: labels_list[idx] for idx, r in enumerate(active_rows)}
        elif len(labels_list) == resolved_rows:
            row_label_map = {r: labels_list[r] for r in active_rows}
        else:
            raise ValueError(
                f"row_labels length ({len(labels_list)}) must match active rows "
                f"({len(active_rows)}) or total rows ({resolved_rows})"
            )
    else:
        generated = amc_row_labels(len(active_rows), skip_i=resolved_skip_i)
        row_label_map = {r: generated[idx] for idx, r in enumerate(active_rows)}

    def _is_not_a_seat(r: int, c: int) -> bool:
        if r in gap_row_set or c in aisle_set or (r, c) in not_seat_set:
            return True
        if r in span_map:
            start_c, end_c = span_map[r]
            if not (start_c <= c < end_c):
                return True
        return False

    accessible_set = wheelchair_set | companion_set
    for lr, lc in sorted(loveseat_left_set):
        if not (0 <= lr < resolved_rows and 0 <= lc < resolved_cols):
            raise ValueError(
                f"Invalid loveseat pair ({lr}, {lc}): outside grid bounds "
                f"({resolved_rows}x{resolved_cols})"
            )
        if lc + 1 >= resolved_cols:
            raise ValueError(
                f"Invalid loveseat pair ({lr}, {lc}): right seat ({lr}, {lc + 1}) "
                f"exceeds columns={resolved_cols}"
            )
        if _is_not_a_seat(lr, lc) or _is_not_a_seat(lr, lc + 1):
            raise ValueError(
                f"Invalid loveseat pair ({lr}, {lc}): both ({lr}, {lc}) and "
                f"({lr}, {lc + 1}) must be active seats"
            )
        if (lr, lc) in accessible_set or (lr, lc + 1) in accessible_set:
            raise ValueError(
                f"Invalid loveseat pair ({lr}, {lc}): collides with "
                "Wheelchair/Companion seat"
            )
        if (lr, lc + 1) in loveseat_left_set:
            raise ValueError(
                f"Invalid loveseat pair ({lr}, {lc}): overlaps adjacent "
                f"loveseat pair ({lr}, {lc + 1})"
            )

    seats: list[dict[str, Any]] = []
    for r in range(resolved_rows):
        active_cols = [c for c in range(resolved_cols) if not _is_not_a_seat(r, c)]
        active_set = set(active_cols)
        num_by_col: dict[int, int] = {}
        total_in_row = len(active_cols)
        for pos, c in enumerate(active_cols):
            num_by_col[c] = (total_in_row - pos) if resolved_rtl else (pos + 1)

        label = row_label_map.get(r, "")
        for c in range(resolved_cols):
            coord = (r, c)
            if c not in active_set:
                seats.append(
                    {
                        "available": False,
                        "column": c + resolved_base,
                        "row": r + resolved_base,
                        "name": "",
                        "type": "NotASeat",
                        "seatTier": seat_tier,
                        "shouldDisplay": False,
                    }
                )
                continue

            seat_name = f"{label}{num_by_col[c]}"
            if coord in wheelchair_set:
                seat_type = "Wheelchair"
            elif coord in companion_set:
                seat_type = "Companion"
            elif coord in loveseat_left_set:
                seat_type = "LoveSeatLeft"
            elif (r, c - 1) in loveseat_left_set and (c - 1) in active_set:
                seat_type = "LoveSeatRight"
            else:
                seat_type = "CanReserve"

            is_sold = seat_name in sold_names or coord in sold_coord_set
            is_unavail = coord in unavail_coord_set
            available = not (is_sold or is_unavail)
            should_display = not is_unavail

            seats.append(
                {
                    "available": available,
                    "column": c + resolved_base,
                    "row": r + resolved_base,
                    "name": seat_name,
                    "type": seat_type,
                    "seatTier": seat_tier,
                    "shouldDisplay": should_display,
                }
            )

    layout = {
        "rows": resolved_rows,
        "columns": resolved_cols,
        "seats": seats,
        "error": None,
    }
    if as_rsc_envelope:
        return {
            "showtime": {
                "showtimeId": int(resolved_sid) if resolved_sid.isdigit() else resolved_sid,
                "seatingLayout": layout,
                "theatre": {"name": resolved_name, "slug": resolved_slug},
                "attributes": {"edges": [{"node": {"code": a}} for a in resolved_attrs]},
                "showtimeHeaderInfoAttributes": {"edges": []},
                "auditorium": resolved_auditorium,
            }
        }
    return {
        "showtime_id": resolved_sid,
        "theatre_slug": resolved_slug,
        "theatre_name": resolved_name,
        "auditorium": resolved_auditorium,
        "attributes": resolved_attrs,
        "source": source if source is not None else "rsc",
        "seatingLayout": layout,
    }


def make_seatmap_payload(**kwargs: Any) -> SeatMapPayload:
    """Build and validate a `SeatMapPayload` model instance via `make_raw_amc_payload`."""
    from src.models.schemas import SeatMapPayload

    kwargs.pop("as_rsc_envelope", None)
    raw = make_raw_amc_payload(as_rsc_envelope=False, **kwargs)
    return SeatMapPayload.model_validate(raw)


def _to_rsc_seatmap_envelope(payload_or_envelope: Mapping[str, Any]) -> dict[str, Any]:
    if "showtime" in payload_or_envelope and isinstance(payload_or_envelope["showtime"], Mapping):
        return dict(payload_or_envelope)
    sid = str(payload_or_envelope.get("showtime_id", "148392677"))
    attrs = list(payload_or_envelope.get("attributes") or [])
    return {
        "showtime": {
            "showtimeId": int(sid) if sid.isdigit() else sid,
            "seatingLayout": payload_or_envelope["seatingLayout"],
            "theatre": {
                "name": payload_or_envelope.get("theatre_name") or "AMC Lincoln Square 13",
                "slug": payload_or_envelope.get("theatre_slug") or "amc-lincoln-square-13",
            },
            "attributes": {"edges": [{"node": {"code": a}} for a in attrs]},
            "showtimeHeaderInfoAttributes": {"edges": []},
            "auditorium": payload_or_envelope.get("auditorium"),
        }
    }


def _json_dumps_for_script(value: Any, **kwargs: Any) -> str:
    """Serialize `value` as JSON safe for embedding inside an HTML `<script>` element."""
    return json.dumps(value, **kwargs).replace("<", "\\u003c").replace(">", "\\u003e")


def build_rsc_seatmap_html(
    payload_or_envelope: Mapping[str, Any],
    *,
    chunk_id: str = "f",
    split_chunks: bool = False,
    include_noise_chunks: bool = True,
) -> str:
    """Wrap a seat-map payload inside Next.js App Router `self.__next_f.push` HTML."""
    envelope = _to_rsc_seatmap_envelope(payload_or_envelope)
    flight_line = f"{chunk_id}:{json.dumps(envelope, separators=(',', ':'))}\n"
    scripts: list[str] = []
    if include_noise_chunks:
        noise = '1:I[1234,["app/layout"],""]\n'
        scripts.append(f"<script>self.__next_f.push([1,{_json_dumps_for_script(noise)}])</script>")
    if split_chunks and len(flight_line) > 20:
        midpoint = len(flight_line) // 2
        part1 = flight_line[:midpoint]
        part2 = flight_line[midpoint:]
        scripts.append(f"<script>self.__next_f.push([1,{_json_dumps_for_script(part1)}])</script>")
        scripts.append(f"<script>self.__next_f.push([1,{_json_dumps_for_script(part2)}])</script>")
    else:
        scripts.append(
            f"<script>self.__next_f.push([1,{_json_dumps_for_script(flight_line)}])</script>"
        )
    body = "\n".join(scripts)
    return f"<!DOCTYPE html><html><head><title>Seats</title></head><body>{body}</body></html>"


def _coerce_bool_flag(raw_value: Any, *, default: bool = False) -> bool:
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, str):
        norm = raw_value.strip().lower()
        if norm in {"true", "1", "yes", "on"}:
            return True
        if norm in {"false", "0", "no", "off", ""}:
            return False
        return False
    return bool(raw_value)


def build_rsc_showtimes_html(
    *,
    theater_slug: str,
    theater_name: str,
    theater_id: int = 2116,
    movies: Sequence[Mapping[str, Any]],
    showtimes: Sequence[Mapping[str, Any]],
    date_ny: str = "2026-11-28",
) -> str:
    """Build realistic Next.js App Router showtimes RSC + DOM HTML for a theater/date."""
    showtimes_by_movie: dict[str, list[dict[str, Any]]] = {}
    links_html: list[str] = []
    for st in showtimes:
        m_slug = str(st.get("movieSlug") or st.get("movie_slug") or "")
        sid = st.get("showtimeId") or st.get("showtime_id")
        raw_attrs = st.get("attributes")
        if isinstance(raw_attrs, Mapping) and "edges" in raw_attrs:
            attrs_obj = dict(raw_attrs)
        else:
            attr_list = list(raw_attrs or st.get("raw_attributes") or [])
            attrs_obj = {"edges": [{"node": {"code": str(a)}} for a in attr_list]}
        header_attrs = st.get("showtimeHeaderInfoAttributes")
        if not isinstance(header_attrs, Mapping):
            header_attrs = {"edges": []}

        raw_dt_val = st.get("showDateTimeUtc") or st.get("starts_at_utc")
        if isinstance(raw_dt_val, datetime):
            utc_dt = (
                raw_dt_val.replace(tzinfo=timezone.utc)
                if raw_dt_val.tzinfo is None
                else raw_dt_val.astimezone(timezone.utc)
            )
            serialized_dt: Any = utc_dt.isoformat().replace("+00:00", "Z")
        else:
            serialized_dt = raw_dt_val

        raw_sold_out = st.get("isSoldOut")
        if raw_sold_out is None:
            raw_sold_out = st.get("is_sold_out", False)

        st_node = {
            "showtimeId": int(sid) if str(sid).isdigit() else sid,
            "policyCodes": list(st.get("policyCodes", [])),
            "hasTrailers": _coerce_bool_flag(st.get("hasTrailers"), default=True),
            "status": st.get("status", "Sellable"),
            "isSoldOut": _coerce_bool_flag(raw_sold_out, default=False),
            "showDateTimeUtc": serialized_dt,
            "display": st.get("display", {"time": "7:30", "amPm": "pm"}),
            "discountMatineeMessage": st.get("discountMatineeMessage"),
            "maximumIntendedAttendance": st.get("maximumIntendedAttendance"),
            "auditorium": st.get("auditorium"),
            "attributes": attrs_obj,
            "showtimeHeaderInfoAttributes": dict(header_attrs),
        }
        showtimes_by_movie.setdefault(m_slug, []).append(st_node)
        escaped_sid = html.escape(str(sid), quote=True)
        links_html.append(f'<a href="/showtimes/{escaped_sid}">{escaped_sid}</a>')

    movie_index: list[dict[str, Any]] = []
    movie_trees: list[dict[str, Any]] = []
    for idx, movie in enumerate(movies):
        m_slug = str(movie["slug"])
        m_name = str(movie["name"])
        if "movieId" not in movie:
            m_id: int | None = 70000 + idx
        elif movie["movieId"] is None:
            m_id = None
        else:
            m_id = int(movie["movieId"])
        movie_index.append({"name": m_name, "slug": m_slug, "movieId": m_id})
        movie_trees.append(
            {
                "name": m_name,
                "slug": m_slug,
                "movieId": m_id,
                "showtimes": showtimes_by_movie.get(m_slug, []),
            }
        )

    rsc_payload = {
        "theatre": {
            "slug": theater_slug,
            "name": theater_name,
            "postalCode": "10023",
            "theatreId": theater_id,
            "stateCode": "NY",
            "marketName": "New York City",
            "utcOffset": "-05:00",
            "deliveryToSeat": False,
        },
        "selectedDate": date_ny,
        "moviesIndex": movie_index,
        "movies": movie_trees,
    }
    flight_line = f"5:{json.dumps(rsc_payload, separators=(',', ':'))}\n"
    select_html = (
        f'<select name="date">'
        f'<option value="">Today</option>'
        f'<option value="{html.escape(date_ny, quote=True)}" selected>{html.escape(date_ny)}</option>'
        f"</select>"
    )
    return (
        "<!DOCTYPE html><html><body>"
        f"{select_html}"
        f"{''.join(links_html)}"
        f"<script>self.__next_f.push([1,{_json_dumps_for_script(flight_line)}])</script>"
        "</body></html>"
    )


def build_seatmap_dom_html(raw_payload: Mapping[str, Any]) -> str:
    """Build AMC `div[role="grid"][aria-label="Seat Selection Map"]` fallback HTML."""
    if "showtime" in raw_payload and isinstance(raw_payload["showtime"], Mapping):
        layout = raw_payload["showtime"]["seatingLayout"]
    else:
        layout = raw_payload["seatingLayout"]

    declared_rows = int(layout["rows"])
    declared_cols = int(layout["columns"])
    seats = list(layout["seats"])

    if not seats:
        return (
            "<!DOCTYPE html><html><body>"
            f'<div role="grid" aria-label="Seat Selection Map" '
            f'style="grid-template-columns:repeat({declared_cols}, 70px)">'
            "</div></body></html>"
        )

    seat_rows = [int(s["row"]) for s in seats]
    seat_cols = [int(s["column"]) for s in seats]
    min_r, max_r = min(seat_rows), max(seat_rows)
    min_c, max_c = min(seat_cols), max(seat_cols)

    if 0 in seat_rows or 0 in seat_cols:
        base_r = 0
        base_c = 0
    elif max_r >= declared_rows or max_c >= declared_cols:
        base_r = 1
        base_c = 1
    else:
        base_r = 0 if (min_r == 0 or min_c == 0) else 1
        base_c = base_r

    row_start = min(base_r, min_r)
    row_end = max(base_r + declared_rows - 1, max_r)
    col_start = min(base_c, min_c)
    col_end = max(base_c + declared_cols - 1, max_c)
    grid_cols = col_end - col_start + 1

    by_row_col: dict[tuple[int, int], Mapping[str, Any]] = {}
    rows_with_entries: set[int] = set()
    for seat in seats:
        r_idx = int(seat["row"])
        c_idx = int(seat["column"])
        rows_with_entries.add(r_idx)
        key = (r_idx, c_idx)
        existing = by_row_col.get(key)
        if existing is None or (
            existing.get("type") == "NotASeat" and seat.get("type") != "NotASeat"
        ):
            by_row_col[key] = seat

    row_blocks: list[str] = []
    for row_idx in range(row_start, row_end + 1):
        if row_idx not in rows_with_entries:
            row_blocks.append('<div role="row"></div>')
            continue
        cells: list[str] = []
        for col_idx in range(col_start, col_end + 1):
            seat = by_row_col.get((row_idx, col_idx))
            if seat is None or str(seat.get("type", "CanReserve")) == "NotASeat":
                cells.append("<div></div>")
                continue

            seat_type = str(seat.get("type", "CanReserve"))
            name = html.escape(str(seat.get("name", "")), quote=True)
            is_disabled = not bool(seat.get("available", False))
            cursor_cls = "cursor-not-allowed" if is_disabled else "cursor-pointer"
            fill_hex = "#4D4337" if is_disabled else "#DFC66B"
            occ = "Occupied " if is_disabled else ""
            if seat_type == "Wheelchair":
                aria_label = f"{occ}Wheelchair Space {name}"
            elif seat_type == "Companion":
                aria_label = f"{occ}Wheelchair Companion {name}"
            elif seat_type in ("LoveSeatLeft", "LoveSeatRight"):
                aria_label = f"{occ}AMC Love Seat {name}"
            else:
                aria_label = f"{occ}AMC Seat {name}"
            disabled_attr = ' disabled=""' if is_disabled else ""
            cells.append(
                f'<div role="gridcell" tabindex="-1" class="contents">'
                f'<label class="{cursor_cls}">'
                f'<input type="checkbox" readonly="" aria-label="{aria_label}" '
                f'name="{name}"{disabled_attr}>'
                f'<svg viewBox="0 0 84 84">'
                f'<path d="M10 10h64v64H10z"></path>'
                f'<path fill="{fill_hex}" d="M14 14h56v56H14z"></path>'
                f"</svg></label></div>"
            )
        row_blocks.append(f'<div role="row">{"".join(cells)}</div>')

    return (
        "<!DOCTYPE html><html><body>"
        f'<div role="grid" aria-label="Seat Selection Map" '
        f'style="grid-template-columns:repeat({grid_cols}, 70px)">'
        f'{"".join(row_blocks)}'
        "</div></body></html>"
    )


@pytest.fixture
def raw_amc_payload_factory() -> Callable[..., dict[str, Any]]:
    """Pytest fixture providing `make_raw_amc_payload`."""
    return make_raw_amc_payload


@pytest.fixture
def seatmap_payload_factory() -> Callable[..., SeatMapPayload]:
    """Pytest fixture providing `make_seatmap_payload`."""
    return make_seatmap_payload


# ---------------------------------------------------------------------------
# Fixture/Factory #5: ShowtimeCandidate
# ---------------------------------------------------------------------------

_ATTR_CODE_FOR_FORMAT: dict[str, str] = {
    "IMAX_70MM": "imax70mm",
    "IMAX_LASER": "imaxwithlaseratamc",
    "IMAX": "imax",
    "DOLBY": "dolbycinemaatamcprime",
    "PRIME": "amcprime",
    "XL": "xl",
    "LASER": "laseratamc",
    "REALD_3D": "reald3d",
    "SCREENX": "screenx",
    "STANDARD": "standard",
}

_ATTR_CODE_FOR_SEATING: dict[str, str] = {
    "RECLINER": "reclinerseating",
    "CLUB_ROCKER": "amcclubrockers",
    "RESERVED": "reservedseating",
}

_FALLBACK_FORMAT_FROM_CODE: dict[str, str] = {
    "imax70mm": "IMAX_70MM",
    "imaxwithlaseratamc": "IMAX_LASER",
    "imax": "IMAX",
    "dolbycinemaatamcprime": "DOLBY",
    "dolbycinema": "DOLBY",
    "amcprime": "PRIME",
    "primeatamc": "PRIME",
    "xl": "XL",
    "xlatamc": "XL",
    "laseratamc": "LASER",
    "reald3d": "REALD_3D",
    "screenx": "SCREENX",
    "standard": "STANDARD",
}

_FALLBACK_SEATING_FROM_CODE: dict[str, str] = {
    "reclinerseating": "RECLINER",
    "signaturerecliners": "RECLINER",
    "amcclubrockers": "CLUB_ROCKER",
    "clubrockers": "CLUB_ROCKER",
    "reservedseating": "RESERVED",
}


def _derive_movie_slug(movie_title: str) -> str:
    if movie_title == "Dune: Part Two":
        return "dune-part-two-75341"
    slug_base = re.sub(r"[^a-z0-9]+", "-", movie_title.lower()).strip("-")
    return f"{slug_base}-99999" if slug_base else "movie-99999"


def make_showtime_candidate(
    *,
    showtime_id: str | int = "148392677",
    movie_title: str = "Dune: Part Two",
    movie_slug: str | None = None,
    movie_id: int | None = None,
    theater_slug: str = "amc-lincoln-square-13",
    theater_name: str | None = None,
    borough: str | None = None,
    starts_at_utc: datetime | str | None = None,
    show_date_time_utc: datetime | str | None = None,
    formats: Sequence[FormatEnum | str] | None = None,
    seating: Sequence[SeatingEnum | str] | None = None,
    amenities: Sequence[str] = (),
    raw_attributes: Sequence[str] | None = None,
    dead_letter_path: Path | None = None,
    auditorium: str | None = "Auditorium 13",
    status: str | None = "Sellable",
    is_sold_out: bool = False,
    discount_matinee_message: str | None = None,
    booking_url: str | None = None,
    priority_score: float = 0.0,
) -> ShowtimeCandidate:
    """Build a valid `ShowtimeCandidate` with NY timezone conversion and registry fill."""
    from src.models.schemas import FormatEnum, SeatingEnum, ShowtimeCandidate

    sid = str(showtime_id).strip()
    resolved_movie_slug = (
        movie_slug if movie_slug is not None else _derive_movie_slug(movie_title)
    )
    raw_dt = starts_at_utc if starts_at_utc is not None else show_date_time_utc
    if raw_dt is None:
        dt_utc = datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc)
    elif isinstance(raw_dt, str):
        dt_str = raw_dt.strip()
        if dt_str.endswith(("Z", "z")):
            dt_str = dt_str[:-1] + "+00:00"
        parsed = datetime.fromisoformat(dt_str)
        dt_utc = (
            parsed.replace(tzinfo=timezone.utc)
            if parsed.tzinfo is None
            else parsed.astimezone(timezone.utc)
        )
    else:
        dt_utc = (
            raw_dt.replace(tzinfo=timezone.utc)
            if raw_dt.tzinfo is None
            else raw_dt.astimezone(timezone.utc)
        )
    dt_nyc = dt_utc.astimezone(NY_TZ)

    reg_name, reg_borough = _lookup_theater_meta(theater_slug)
    resolved_name = theater_name or reg_name
    resolved_borough = borough or reg_borough

    resolved_formats: list[FormatEnum]
    resolved_seating: list[SeatingEnum]
    resolved_amenities = list(amenities)
    resolved_raw_attrs: list[str]

    mapped_attr: Any = None
    if raw_attributes is not None and (formats is None or seating is None):
        try:
            from src.discovery.attribute_mapper import normalize_attributes

            if dead_letter_path is not None:
                mapped_attr = normalize_attributes(
                    list(raw_attributes),
                    dead_letter_path=dead_letter_path,
                )
            else:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    mapped_attr = normalize_attributes(
                        list(raw_attributes),
                        dead_letter_path=Path(tmp_dir) / "attributes.log",
                    )
        except ImportError:
            mapped_attr = None

    if formats is not None:
        resolved_formats = [
            f if isinstance(f, FormatEnum) else FormatEnum(str(f).upper())
            for f in formats
        ]
    elif raw_attributes is not None:
        if mapped_attr is not None:
            resolved_formats = list(mapped_attr.formats)
        else:
            resolved_formats = []
            for code in raw_attributes:
                key = code.strip().lower()
                if key in _FALLBACK_FORMAT_FROM_CODE:
                    resolved_formats.append(FormatEnum(_FALLBACK_FORMAT_FROM_CODE[key]))
    else:
        resolved_formats = [FormatEnum.IMAX_LASER]

    if seating is not None:
        resolved_seating = [
            s if isinstance(s, SeatingEnum) else SeatingEnum(str(s).upper())
            for s in seating
        ]
    elif raw_attributes is not None:
        if mapped_attr is not None:
            resolved_seating = list(mapped_attr.seating)
        else:
            resolved_seating = []
            for code in raw_attributes:
                key = code.strip().lower()
                if key in _FALLBACK_SEATING_FROM_CODE:
                    resolved_seating.append(SeatingEnum(_FALLBACK_SEATING_FROM_CODE[key]))
    else:
        resolved_seating = [SeatingEnum.CLUB_ROCKER]

    if (
        mapped_attr is not None
        and not resolved_amenities
        and hasattr(mapped_attr, "amenities")
    ):
        resolved_amenities = list(mapped_attr.amenities)

    if raw_attributes is not None:
        resolved_raw_attrs = list(raw_attributes)
    else:
        resolved_raw_attrs = [
            _ATTR_CODE_FOR_FORMAT.get(f.value, f.value.lower())
            for f in resolved_formats
        ] + [
            _ATTR_CODE_FOR_SEATING.get(s.value, s.value.lower())
            for s in resolved_seating
        ]

    resolved_url = booking_url or f"https://www.amctheatres.com/showtimes/{sid}/seats"
    return ShowtimeCandidate(
        showtime_id=sid,
        movie_title=movie_title,
        movie_slug=resolved_movie_slug,
        movie_id=movie_id,
        theater_slug=theater_slug,
        theater_name=resolved_name,
        borough=resolved_borough,
        starts_at_utc=dt_utc,
        starts_at_nyc=dt_nyc,
        formats=resolved_formats,
        seating=resolved_seating,
        amenities=resolved_amenities,
        raw_attributes=resolved_raw_attrs,
        auditorium=auditorium,
        status=status,
        is_sold_out=is_sold_out,
        discount_matinee_message=discount_matinee_message,
        booking_url=resolved_url,
        priority_score=priority_score,
    )


@pytest.fixture
def showtime_candidate_factory(
    isolated_settings: Settings,
) -> Callable[..., ShowtimeCandidate]:
    """Pytest fixture providing `make_showtime_candidate` isolated to `tmp_path`."""
    default_dl_path = isolated_settings.dead_letter_dir / "attributes.log"

    def _factory(**kwargs: Any) -> ShowtimeCandidate:
        if "dead_letter_path" not in kwargs:
            kwargs["dead_letter_path"] = default_dl_path
        return make_showtime_candidate(**kwargs)

    return _factory


# ---------------------------------------------------------------------------
# Fixture/Factory #6: FakeShowtimeProvider
# ---------------------------------------------------------------------------


class ScriptedSequence:
    """Explicit multi-attempt outcome sequence for retry and `--watch` simulation."""

    def __init__(self, items: Sequence[Any], *, repeat_last: bool = True) -> None:
        if not items:
            raise ValueError("ScriptedSequence requires at least one item")
        self._items = deque(items)
        self._last = items[-1]
        self._repeat_last = repeat_last

    def next_outcome(self) -> Any:
        if self._items:
            val = self._items.popleft()
            self._last = val
            return val
        if self._repeat_last:
            return self._last
        raise RuntimeError("ScriptedSequence exhausted")


@dataclass(slots=True)
class ShowtimeCallRecord:
    theater_slug: str
    date_ny: date
    movie_query: str | None
    call_index: int
    outcome: Literal["ok", "error"] = "ok"
    error_repr: str | None = None

    def as_tuple(self) -> tuple[str, date]:
        return (self.theater_slug, self.date_ny)


def _normalize_theater_date_map(
    mapping: Mapping[Any, Any] | None,
) -> dict[tuple[str, str] | str, Any]:
    normalized: dict[tuple[str, str] | str, Any] = {}
    if not mapping:
        return normalized
    for key, val in mapping.items():
        if isinstance(key, tuple) and len(key) == 2:
            slug = str(key[0]).strip().casefold()
            dt_val = key[1]
            dt_key = dt_val.isoformat() if isinstance(dt_val, date) else str(dt_val).strip()
            normalized[(slug, dt_key)] = val
        else:
            normalized[str(key).strip().casefold()] = val
    return normalized


def _default_matches_movie(candidate: Any, movie_query: str) -> bool:
    try:
        from src.discovery.movie_resolver import matches_movie_query

        return bool(
            matches_movie_query(
                movie_query,
                str(getattr(candidate, "movie_title", "")),
                str(getattr(candidate, "movie_slug", "")),
            )
        )
    except ImportError:
        pass
    norm_q = re.sub(r"[^a-z0-9]+", " ", movie_query.casefold()).strip()
    if not norm_q:
        return True
    title = re.sub(r"[^a-z0-9]+", " ", str(getattr(candidate, "movie_title", "")).casefold()).strip()
    slug = re.sub(r"[^a-z0-9]+", " ", str(getattr(candidate, "movie_slug", "")).casefold()).strip()
    return norm_q in title or norm_q in slug


class FakeShowtimeProvider:
    """Offline `ShowtimeProvider` stub recording call_log and supporting scripted outcomes."""

    def __init__(
        self,
        candidates_by_theater_date: Mapping[Any, Any] | None = None,
        *,
        errors_by_theater_date: Mapping[Any, Any] | None = None,
        default_candidates: Sequence[Any] = (),
        filter_movie_query: bool = True,
    ) -> None:
        self._candidates = _normalize_theater_date_map(candidates_by_theater_date)
        self._errors = _normalize_theater_date_map(errors_by_theater_date)
        self._default_candidates = list(default_candidates)
        self.filter_movie_query = filter_movie_query
        self.call_log: list[ShowtimeCallRecord] = []

    @property
    def called_slugs(self) -> set[str]:
        return {rec.theater_slug for rec in self.call_log}

    @property
    def called_keys(self) -> list[tuple[str, date]]:
        return [(rec.theater_slug, rec.date_ny) for rec in self.call_log]

    def reset_log(self) -> None:
        self.call_log.clear()

    def _resolve_entry(self, slug: str, date_ny: date) -> Any:
        norm_slug = slug.strip().casefold()
        iso = date_ny.isoformat()
        for store in (self._errors, self._candidates):
            if (norm_slug, iso) in store and store[(norm_slug, iso)] is not None:
                return store[(norm_slug, iso)]
            if norm_slug in store and store[norm_slug] is not None:
                return store[norm_slug]
        return list(self._default_candidates)

    async def fetch_theater_showtimes(
        self,
        theater: TheaterCapability | str,
        date_ny: date,
        movie_query: str | None = None,
    ) -> list[ShowtimeCandidate]:
        slug = theater.slug if hasattr(theater, "slug") else str(theater)
        record = ShowtimeCallRecord(
            theater_slug=slug,
            date_ny=date_ny,
            movie_query=movie_query,
            call_index=len(self.call_log),
        )
        self.call_log.append(record)

        action = self._resolve_entry(slug, date_ny)
        try:
            if isinstance(action, ScriptedSequence):
                action = action.next_outcome()
            if callable(action) and not isinstance(action, type):
                action = action(theater, date_ny, movie_query)
                if inspect.isawaitable(action):
                    action = await action

            if isinstance(action, type) and issubclass(action, BaseException):
                raise action(f"Injected error for {slug} on {date_ny}")
            if isinstance(action, BaseException):
                raise action

            results = list(action) if action is not None else []
            if self.filter_movie_query and movie_query:
                results = [c for c in results if _default_matches_movie(c, movie_query)]
            return results
        except BaseException as exc:
            record.outcome = "error"
            record.error_repr = repr(exc)
            raise


def make_fake_showtime_provider(
    candidates_by_theater_date: Mapping[Any, Any] | None = None,
    *,
    errors_by_theater_date: Mapping[Any, Any] | None = None,
    default_candidates: Sequence[Any] = (),
    filter_movie_query: bool = True,
) -> FakeShowtimeProvider:
    """Create a configured `FakeShowtimeProvider` stub."""
    return FakeShowtimeProvider(
        candidates_by_theater_date=candidates_by_theater_date,
        errors_by_theater_date=errors_by_theater_date,
        default_candidates=default_candidates,
        filter_movie_query=filter_movie_query,
    )


@pytest.fixture
def fake_showtime_provider() -> Callable[..., FakeShowtimeProvider]:
    """Pytest fixture providing `make_fake_showtime_provider`."""
    return make_fake_showtime_provider


# ---------------------------------------------------------------------------
# Fixture/Factory #7: FakeSeatMapFetcher & FakeBrowserPool/Page/Response
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class InjectedHTTPError:
    status_code: int
    body: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def forbidden(cls, body: str = "Attention Required! | Cloudflare") -> InjectedHTTPError:
        return cls(status_code=403, body=body)

    @classmethod
    def rate_limited(cls, body: str = "Too Many Requests", retry_after: str = "2") -> InjectedHTTPError:
        return cls(status_code=429, body=body, headers={"Retry-After": retry_after})


@dataclass(slots=True)
class InjectedSoftError500:
    body: str = "ERROR 500 This may end up in the outtakes"
    status_code: int = 200


class FakeWAFError(RuntimeError):
    """Fallback WAF/rate-limit error carrying HTTP metadata when rate_governor is absent."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 403,
        body: str = "",
        theater_slug: str = "unknown",
        headers: Mapping[str, str] | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.theater_slug = theater_slug
        self.headers: dict[str, str] = dict(headers) if headers else {}
        self.retry_after = retry_after
        self.is_waf = True


class _FallbackSchemaDriftError(ValueError):
    """Fallback SchemaDriftError used only if `src.ingestion.schema_guard` is not yet on disk."""


@dataclass(slots=True)
class SeatFetchRecord:
    showtime_id: str
    theater_slug: str
    attempt: int
    status_code: int | None = 200
    outcome: Literal["ok", "error", "skipped_circuit", "skipped_budget"] = "ok"
    error_type: str | None = None
    error_repr: str | None = None


@dataclass(slots=True)
class FakeSeatMapResult:
    showtime_id: str
    payload: Any = None
    source: str = "xhr"
    error: BaseException | None = None


def _parse_numeric_retry_after(raw_value: Any) -> float | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        return val if math.isfinite(val) and val >= 0 else None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if math.isfinite(val) and val >= 0 else None
    except ValueError:
        return None


def _build_waf_exception(
    err: InjectedHTTPError | InjectedSoftError500,
    theater_slug: str,
) -> BaseException:
    msg = (
        f"Soft ERROR 500 WAF block at {theater_slug}: {err.body}"
        if isinstance(err, InjectedSoftError500)
        else f"HTTP {err.status_code} WAF/rate-limit at {theater_slug}: {err.body}"
    )
    raw_headers = getattr(err, "headers", None)
    headers: dict[str, str] = (
        {str(k): str(v) for k, v in raw_headers.items()}
        if isinstance(raw_headers, Mapping)
        else {}
    )
    raw_retry_after = getattr(err, "retry_after", None)
    if raw_retry_after is None:
        for k, v in headers.items():
            if str(k).casefold() == "retry-after":
                raw_retry_after = v
                break
    retry_after = _parse_numeric_retry_after(raw_retry_after)

    for mod_name in ("src.ingestion.rate_governor", "src.ingestion.exceptions"):
        try:
            mod = __import__(mod_name, fromlist=["WAFChallengeError", "WAFBlockedError"])
            for cls_name in ("WAFChallengeError", "WAFBlockedError"):
                exc_cls = getattr(mod, cls_name, None)
                if exc_cls is not None:
                    inst: BaseException | None = None
                    for ctor_kwargs in (
                        {
                            "status_code": err.status_code,
                            "body": err.body,
                            "theater_slug": theater_slug,
                            "retry_after": retry_after,
                            "headers": dict(headers),
                        },
                        {
                            "status_code": err.status_code,
                            "body": err.body,
                            "theater_slug": theater_slug,
                            "retry_after": retry_after,
                        },
                        {
                            "status_code": err.status_code,
                            "body": err.body,
                            "theater_slug": theater_slug,
                        },
                        {
                            "status_code": err.status_code,
                            "theater_slug": theater_slug,
                        },
                        {},
                    ):
                        try:
                            inst = exc_cls(msg, **ctor_kwargs)
                            break
                        except TypeError:
                            continue
                    if inst is not None:
                        for attr_name, attr_val in (
                            ("status_code", err.status_code),
                            ("body", err.body),
                            ("theater_slug", theater_slug),
                            ("headers", dict(headers)),
                            ("retry_after", retry_after),
                        ):
                            try:
                                setattr(inst, attr_name, attr_val)
                            except (AttributeError, TypeError):
                                pass
                        return inst
        except ImportError:
            continue
    return FakeWAFError(
        msg,
        status_code=err.status_code,
        body=err.body,
        theater_slug=theater_slug,
        headers=headers,
        retry_after=retry_after,
    )


def _validate_with_schema_guard(
    raw_payload: Mapping[str, Any],
    showtime_id: str,
    dead_letter_dir: Path | None,
) -> SeatMapPayload:
    try:
        from src.ingestion.schema_guard import validate_seat_map

        if dead_letter_dir is not None:
            try:
                return validate_seat_map(
                    dict(raw_payload), showtime_id, dead_letter_dir=dead_letter_dir
                )
            except TypeError:
                return validate_seat_map(dict(raw_payload), showtime_id)
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                return validate_seat_map(
                    dict(raw_payload), showtime_id, dead_letter_dir=Path(tmp_dir)
                )
            except TypeError:
                return validate_seat_map(dict(raw_payload), showtime_id)
    except ImportError:
        pass

    from src.models.schemas import SeatMapPayload

    try:
        return SeatMapPayload.model_validate(dict(raw_payload))
    except Exception as exc:
        if dead_letter_dir is not None:
            dead_letter_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            out_path = dead_letter_dir / f"{ts}_{showtime_id}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "showtime_id": showtime_id,
                        "error": str(exc),
                        "payload": dict(raw_payload),
                    },
                    default=str,
                    indent=2,
                ),
                encoding="utf-8",
            )
        raise _FallbackSchemaDriftError(f"Schema drift for {showtime_id}: {exc}") from exc


class FakeSeatMapFetcher:
    """Offline seat-map fetcher/streamer stub with error injection and call logging."""

    def __init__(
        self,
        payloads_by_id: Mapping[str | int, Any] | None = None,
        *,
        errors_by_id: Mapping[str | int, Any] | None = None,
        default_payload: Any = None,
        validate_with_guard: bool = True,
        dead_letter_dir: Path | None = None,
        governor: Any | None = None,
    ) -> None:
        self._payloads: dict[str, Any] = {
            str(k): v for k, v in (payloads_by_id or {}).items()
        }
        self._errors: dict[str, Any] = {
            str(k): v for k, v in (errors_by_id or {}).items()
        }
        self._default_payload = default_payload
        self.validate_with_guard = validate_with_guard
        self.dead_letter_dir = dead_letter_dir
        self.governor = governor
        self.fetch_log: list[str] = []
        self.detailed_log: list[SeatFetchRecord] = []
        self._attempt_counts: dict[str, int] = {}

    def reset_log(self) -> None:
        self.fetch_log.clear()
        self.detailed_log.clear()
        self._attempt_counts.clear()

    def _resolve_outcome(self, showtime_id: str) -> Any:
        if showtime_id in self._errors:
            return self._errors[showtime_id]
        if showtime_id in self._payloads:
            return self._payloads[showtime_id]
        return self._default_payload

    async def fetch_one(
        self,
        showtime_id: str | int,
        *,
        theater_slug: str = "unknown",
    ) -> SeatMapPayload:
        sid = str(showtime_id)
        attempt = self._attempt_counts.get(sid, 0) + 1
        self._attempt_counts[sid] = attempt
        self.fetch_log.append(sid)
        record = SeatFetchRecord(
            showtime_id=sid,
            theater_slug=theater_slug,
            attempt=attempt,
        )
        self.detailed_log.append(record)

        action = self._resolve_outcome(sid)
        waf_status_code: int | None = None
        try:
            if isinstance(action, ScriptedSequence):
                action = action.next_outcome()
            if callable(action) and not isinstance(action, type):
                action = action(sid, theater_slug, attempt)
                if inspect.isawaitable(action):
                    action = await action

            if isinstance(action, (InjectedHTTPError, InjectedSoftError500)):
                waf_status_code = action.status_code
                raise _build_waf_exception(action, theater_slug)
            if isinstance(action, type) and issubclass(action, BaseException):
                raise action(f"Injected error for {sid}")
            if isinstance(action, BaseException):
                raise action

            if action is None:
                action = make_raw_amc_payload(showtime_id=sid, theatre_slug=theater_slug)

            if isinstance(action, Mapping):
                raw = dict(action)
                if (
                    "showtime" in raw
                    and isinstance(raw["showtime"], Mapping)
                    and "seatingLayout" not in raw
                ):
                    st = raw["showtime"]
                    raw = {
                        "showtime_id": str(st.get("showtimeId", sid)),
                        "theatre_slug": (st.get("theatre") or {}).get("slug", theater_slug),
                        "theatre_name": (st.get("theatre") or {}).get("name"),
                        "auditorium": st.get("auditorium"),
                        "attributes": [
                            e.get("node", {}).get("code", "")
                            for e in ((st.get("attributes") or {}).get("edges") or [])
                            if isinstance(e, dict) and e.get("node", {}).get("code")
                        ],
                        "seatingLayout": st.get("seatingLayout"),
                        "source": "rsc",
                    }
                if self.validate_with_guard:
                    return _validate_with_schema_guard(raw, sid, self.dead_letter_dir)
                from src.models.schemas import SeatMapPayload

                return SeatMapPayload.model_validate(raw)

            return action
        except BaseException as exc:
            record.status_code = (
                waf_status_code
                if waf_status_code is not None
                else getattr(exc, "status_code", None)
            )
            record.outcome = "error"
            record.error_type = type(exc).__name__
            record.error_repr = repr(exc)
            raise

    async def stream(
        self,
        requests: Sequence[Any],
        pool: Any = None,
        governor: Any = None,
        guard: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[FakeSeatMapResult]:
        del pool, guard, kwargs
        active_gov = governor if governor is not None else self.governor

        for req in requests:
            if isinstance(req, Mapping):
                sid = str(req["showtime_id"])
                slug = str(req.get("theater_slug", "unknown"))
            else:
                sid = str(getattr(req, "showtime_id", req))
                slug = str(getattr(req, "theater_slug", "unknown"))

            if active_gov is not None:
                circuit_fn = getattr(active_gov, "is_circuit_open", None)
                if callable(circuit_fn) and circuit_fn(slug):
                    self.detailed_log.append(
                        SeatFetchRecord(
                            showtime_id=sid,
                            theater_slug=slug,
                            attempt=self._attempt_counts.get(sid, 0),
                            status_code=None,
                            outcome="skipped_circuit",
                        )
                    )
                    continue

                reserve_fn = getattr(active_gov, "try_reserve_seat_fetch", None)
                reserved_via_method = False
                if callable(reserve_fn):
                    if not reserve_fn():
                        self.detailed_log.append(
                            SeatFetchRecord(
                                showtime_id=sid,
                                theater_slug=slug,
                                attempt=self._attempt_counts.get(sid, 0),
                                status_code=None,
                                outcome="skipped_budget",
                            )
                        )
                        break
                    reserved_via_method = True

                try:
                    payload = await active_gov.execute(
                        slug,
                        lambda s=sid, t=slug: self.fetch_one(s, theater_slug=t),
                        is_seat_fetch=not reserved_via_method,
                    )
                    yield FakeSeatMapResult(
                        showtime_id=sid,
                        payload=payload,
                        source=getattr(payload, "source", "xhr"),
                    )
                except Exception as exc:
                    yield FakeSeatMapResult(
                        showtime_id=sid,
                        payload=None,
                        source="xhr",
                        error=exc,
                    )
            else:
                try:
                    payload = await self.fetch_one(sid, theater_slug=slug)
                    yield FakeSeatMapResult(
                        showtime_id=sid,
                        payload=payload,
                        source=getattr(payload, "source", "xhr"),
                    )
                except Exception as exc:
                    yield FakeSeatMapResult(
                        showtime_id=sid,
                        payload=None,
                        source="xhr",
                        error=exc,
                    )


def make_fake_seatmap_fetcher(
    payloads_by_id: Mapping[str | int, Any] | None = None,
    *,
    errors_by_id: Mapping[str | int, Any] | None = None,
    default_payload: Any = None,
    validate_with_guard: bool = True,
    dead_letter_dir: Path | None = None,
    governor: Any | None = None,
) -> FakeSeatMapFetcher:
    """Create a configured `FakeSeatMapFetcher` stub."""
    return FakeSeatMapFetcher(
        payloads_by_id=payloads_by_id,
        errors_by_id=errors_by_id,
        default_payload=default_payload,
        validate_with_guard=validate_with_guard,
        dead_letter_dir=dead_letter_dir,
        governor=governor,
    )


@pytest.fixture
def fake_seatmap_fetcher(
    isolated_settings: Settings,
) -> Callable[..., FakeSeatMapFetcher]:
    """Pytest fixture providing `make_fake_seatmap_fetcher` wired to `isolated_settings.dead_letter_dir`."""

    def _factory(
        payloads_by_id: Mapping[str | int, Any] | None = None,
        *,
        errors_by_id: Mapping[str | int, Any] | None = None,
        default_payload: Any = None,
        validate_with_guard: bool = True,
        dead_letter_dir: Path | None = None,
        governor: Any | None = None,
    ) -> FakeSeatMapFetcher:
        return make_fake_seatmap_fetcher(
            payloads_by_id=payloads_by_id,
            errors_by_id=errors_by_id,
            default_payload=default_payload,
            validate_with_guard=validate_with_guard,
            dead_letter_dir=dead_letter_dir or isolated_settings.dead_letter_dir,
            governor=governor,
        )

    return _factory


class FakeResponse:
    """Duck-typed Playwright `Response` for offline `xhr_interceptor` tests."""

    def __init__(
        self,
        url: str,
        *,
        status: int = 200,
        headers: Mapping[str, str] | None = None,
        body: str | bytes = "",
    ) -> None:
        self.url = url
        self.status = status
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self._body = body.encode("utf-8") if isinstance(body, str) else body

    async def text(self) -> str:
        return self._body.decode("utf-8", errors="replace")

    async def body(self) -> bytes:
        return self._body

    async def json(self) -> Any:
        return json.loads(await self.text())


class FakePage:
    """Duck-typed Playwright `Page` firing `"response"` listeners on `goto()`."""

    def __init__(
        self,
        *,
        responses_by_url: Mapping[str, Sequence[FakeResponse] | FakeResponse] | None = None,
        dom_by_url: Mapping[str, str] | None = None,
        default_html: str = "<html><body></body></html>",
        goto_calls: list[str] | None = None,
    ) -> None:
        self._responses_by_url: dict[str, Any] = (
            responses_by_url
            if isinstance(responses_by_url, dict)
            else dict(responses_by_url or {})
        )
        self._dom_by_url: dict[str, str] = (
            dom_by_url if isinstance(dom_by_url, dict) else dict(dom_by_url or {})
        )
        self._default_html = default_html
        self._listeners: dict[str, list[Callable[[Any], Any]]] = {}
        self.current_url: str = ""
        self.goto_calls: list[str] = goto_calls if goto_calls is not None else []

    def on(self, event: str, callback: Callable[[Any], Any]) -> None:
        self._listeners.setdefault(event, []).append(callback)

    def remove_listener(self, event: str, callback: Callable[[Any], Any]) -> None:
        if event in self._listeners:
            self._listeners[event] = [cb for cb in self._listeners[event] if cb is not callback]

    async def goto(self, url: str, **kwargs: Any) -> FakeResponse | None:
        del kwargs
        self.current_url = url
        self.goto_calls.append(url)
        entry = self._responses_by_url.get(url)
        if entry is None:
            for key, candidate in self._responses_by_url.items():
                if key in url:
                    entry = candidate
                    break
        if entry is None:
            responses = [FakeResponse(url, status=200, body=self._default_html)]
        elif isinstance(entry, FakeResponse):
            responses = [entry]
        else:
            responses = list(entry)

        for resp in responses:
            for cb in list(self._listeners.get("response", ())):
                res = cb(resp)
                if inspect.isawaitable(res):
                    await res
        return responses[0] if responses else None

    async def content(self) -> str:
        if self.current_url in self._dom_by_url:
            return self._dom_by_url[self.current_url]
        for key, html_text in self._dom_by_url.items():
            if key in self.current_url:
                return html_text
        resp = self._responses_by_url.get(self.current_url)
        if resp is None:
            for key, candidate in self._responses_by_url.items():
                if key in self.current_url:
                    resp = candidate
                    break
        if isinstance(resp, FakeResponse):
            return await resp.text()
        if isinstance(resp, Sequence) and resp:
            return await resp[0].text()
        return self._default_html

    async def close(self) -> None:
        return None


class _FakePageContextManager:
    def __init__(self, page: FakePage) -> None:
        self._page = page

    async def __aenter__(self) -> FakePage:
        return self._page

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        del exc_type, exc, tb
        return False


class FakeBrowserPool:
    """Offline `BrowserPool` stub yielding isolated `FakePage` instances per acquire."""

    def __init__(self, page: FakePage | None = None) -> None:
        template = page or FakePage()
        self._responses_by_url: dict[str, Any] = template._responses_by_url
        self._dom_by_url: dict[str, str] = template._dom_by_url
        self._default_html: str = template._default_html
        self.goto_calls: list[str] = template.goto_calls
        self.page: FakePage = template
        self.pages: list[FakePage] = []
        self.acquire_count: int = 0

    def _spawn_page(self) -> FakePage:
        self.acquire_count += 1
        spawned = FakePage(
            responses_by_url=self._responses_by_url,
            dom_by_url=self._dom_by_url,
            default_html=self._default_html,
            goto_calls=self.goto_calls,
        )
        self.page = spawned
        self.pages.append(spawned)
        return spawned

    def acquire_page(self) -> _FakePageContextManager:
        return _FakePageContextManager(self._spawn_page())

    async def new_page(self) -> FakePage:
        return self._spawn_page()

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Fixture/Factory #8: Offline Telegram Update, Context, Transcript & Buttons
# ---------------------------------------------------------------------------


def extract_keyboard_buttons(reply_markup: Any) -> list[list[dict[str, Any]]]:
    """Normalize `InlineKeyboardMarkup` or dict/mock markup into button dicts."""
    if reply_markup is None:
        return []
    if isinstance(reply_markup, Mapping):
        rows = reply_markup.get("inline_keyboard", [])
    else:
        rows = getattr(reply_markup, "inline_keyboard", [])
    extracted: list[list[dict[str, Any]]] = []
    for row in rows:
        row_items: list[dict[str, Any]] = []
        for btn in row:
            if isinstance(btn, Mapping):
                row_items.append(
                    {
                        "text": str(btn.get("text", "")),
                        "callback_data": btn.get("callback_data"),
                        "url": btn.get("url"),
                    }
                )
            else:
                row_items.append(
                    {
                        "text": str(getattr(btn, "text", "")),
                        "callback_data": getattr(btn, "callback_data", None),
                        "url": getattr(btn, "url", None),
                    }
                )
        extracted.append(row_items)
    return extracted


def flatten_buttons(reply_markup: Any) -> list[dict[str, Any]]:
    """Flatten 2D extracted inline keyboard buttons into a single list."""
    return [btn for row in extract_keyboard_buttons(reply_markup) for btn in row]


def assert_callback_data_under_64_bytes(reply_markup: Any) -> None:
    """Assert every `callback_data` in `reply_markup` respects Telegram's 64-byte limit."""
    for btn in flatten_buttons(reply_markup):
        cb = btn.get("callback_data")
        if cb is not None:
            encoded = str(cb).encode("utf-8")
            assert len(encoded) <= 64, (
                f"callback_data {cb!r} exceeds 64 bytes ({len(encoded)} bytes)"
            )


@dataclass(slots=True)
class CapturedMessage:
    message_id: int
    chat_id: int
    text: str
    parse_mode: str | None = None
    reply_markup: Any = None
    buttons: list[list[dict[str, Any]]] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)


class TelegramTranscript:
    """Shared transcript capturing every offline Telegram reply, edit, push, and answer."""

    def __init__(self) -> None:
        self.replies: list[CapturedMessage] = []
        self.edits: list[CapturedMessage] = []
        self.bot_messages: list[CapturedMessage] = []
        self.timeline: list[CapturedMessage] = []
        self.callback_answers: list[dict[str, Any]] = []
        self._next_message_id: int = 1000

    def alloc_message_id(self) -> int:
        self._next_message_id += 1
        return self._next_message_id

    def all_texts(self) -> list[str]:
        return [m.text for m in self.timeline]

    def last_message(self) -> CapturedMessage | None:
        return self.timeline[-1] if self.timeline else None

    def last_buttons(self) -> list[list[dict[str, Any]]]:
        msg = self.last_message()
        return msg.buttons if msg is not None else []


@dataclass(slots=True)
class FakeTelegramUser:
    id: int
    username: str = "test_user"
    first_name: str = "Test"
    is_bot: bool = False


@dataclass(slots=True)
class FakeTelegramChat:
    id: int
    type: str = "private"


class FakeTelegramMessage:
    """Duck-typed `telegram.Message` capturing `reply_text` and `edit_text` offline."""

    def __init__(
        self,
        *,
        message_id: int,
        text: str,
        chat: FakeTelegramChat,
        from_user: FakeTelegramUser,
        transcript: TelegramTranscript,
    ) -> None:
        self.message_id = message_id
        self.text = text
        self.chat = chat
        self.chat_id = chat.id
        self.from_user = from_user
        self.transcript = transcript

        async def _reply_text(
            text: str,
            parse_mode: str | None = None,
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            new_id = transcript.alloc_message_id()
            captured = CapturedMessage(
                message_id=new_id,
                chat_id=chat.id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                buttons=extract_keyboard_buttons(reply_markup),
                kwargs=dict(kwargs),
            )
            transcript.replies.append(captured)
            transcript.timeline.append(captured)
            return FakeTelegramMessage(
                message_id=new_id,
                text=text,
                chat=chat,
                from_user=from_user,
                transcript=transcript,
            )

        async def _edit_text(
            text: str,
            parse_mode: str | None = None,
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            captured = CapturedMessage(
                message_id=self.message_id,
                chat_id=chat.id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                buttons=extract_keyboard_buttons(reply_markup),
                kwargs=dict(kwargs),
            )
            transcript.edits.append(captured)
            transcript.timeline.append(captured)
            self.text = text
            return self

        async def _reply_html(
            text: str,
            *,
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            return await _reply_text(
                text, parse_mode="HTML", reply_markup=reply_markup, **kwargs
            )

        self.reply_text = AsyncMock(side_effect=_reply_text)
        self.reply_html = AsyncMock(side_effect=_reply_html)
        self.edit_text = AsyncMock(side_effect=_edit_text)


class FakeCallbackQuery:
    """Duck-typed `telegram.CallbackQuery` capturing `answer` and `edit_message_text`."""

    def __init__(
        self,
        *,
        id: str,
        from_user: FakeTelegramUser,
        data: str,
        message: FakeTelegramMessage,
        transcript: TelegramTranscript,
    ) -> None:
        self.id = id
        self.from_user = from_user
        self.data = data
        self.message = message
        self.transcript = transcript

        async def _answer(
            text: str | None = None,
            show_alert: bool = False,
            **kwargs: Any,
        ) -> bool:
            transcript.callback_answers.append(
                {"text": text, "show_alert": show_alert, **kwargs}
            )
            return True

        async def _edit_message_text(
            text: str,
            parse_mode: str | None = None,
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            captured = CapturedMessage(
                message_id=message.message_id,
                chat_id=message.chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                buttons=extract_keyboard_buttons(reply_markup),
                kwargs=dict(kwargs),
            )
            transcript.edits.append(captured)
            transcript.timeline.append(captured)
            message.text = text
            return message

        async def _edit_message_reply_markup(
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            captured = CapturedMessage(
                message_id=message.message_id,
                chat_id=message.chat_id,
                text=message.text,
                parse_mode=None,
                reply_markup=reply_markup,
                buttons=extract_keyboard_buttons(reply_markup),
                kwargs=dict(kwargs),
            )
            transcript.edits.append(captured)
            transcript.timeline.append(captured)
            return message

        self.answer = AsyncMock(side_effect=_answer)
        self.edit_message_text = AsyncMock(side_effect=_edit_message_text)
        self.edit_message_reply_markup = AsyncMock(side_effect=_edit_message_reply_markup)


class FakeTelegramUpdate:
    """Duck-typed `telegram.Update` for offline Telegram handler tests."""

    def __init__(
        self,
        *,
        update_id: int,
        effective_user: FakeTelegramUser,
        effective_chat: FakeTelegramChat,
        message: FakeTelegramMessage | None,
        callback_query: FakeCallbackQuery | None,
        effective_message: FakeTelegramMessage | None,
        transcript: TelegramTranscript,
    ) -> None:
        self.update_id = update_id
        self.effective_user = effective_user
        self.effective_chat = effective_chat
        self.message = message
        self.callback_query = callback_query
        self.effective_message = effective_message
        self.transcript = transcript


@dataclass
class FakeJob:
    callback: Callable[[Any], Any]
    interval: float | None = None
    when: float | None = None
    data: Any = None
    name: str | None = None
    chat_id: int | None = None
    user_id: int | None = None
    removed: bool = False

    def schedule_removal(self) -> None:
        self.removed = True


class FakeJobQueue:
    """Deterministic offline `JobQueue` for `/watch` handler testing."""

    def __init__(self, context_factory: Callable[[FakeJob], Any] | None = None) -> None:
        self.jobs: list[FakeJob] = []
        self._context_factory = context_factory

    def run_repeating(
        self,
        callback: Callable[[Any], Any],
        interval: Any,
        first: Any = None,
        *,
        data: Any = None,
        name: str | None = None,
        chat_id: int | None = None,
        user_id: int | None = None,
        **kwargs: Any,
    ) -> FakeJob:
        del first, kwargs
        interval_sec = (
            interval.total_seconds()
            if hasattr(interval, "total_seconds")
            else float(interval)
        )
        job = FakeJob(
            callback=callback,
            interval=interval_sec,
            data=data,
            name=name,
            chat_id=chat_id,
            user_id=user_id,
        )
        self.jobs.append(job)
        return job

    def run_once(
        self,
        callback: Callable[[Any], Any],
        when: Any,
        *,
        data: Any = None,
        name: str | None = None,
        chat_id: int | None = None,
        user_id: int | None = None,
        **kwargs: Any,
    ) -> FakeJob:
        del kwargs
        when_sec = when.total_seconds() if hasattr(when, "total_seconds") else float(when)
        job = FakeJob(
            callback=callback,
            when=when_sec,
            data=data,
            name=name,
            chat_id=chat_id,
            user_id=user_id,
        )
        self.jobs.append(job)
        return job

    def get_jobs_by_name(self, name: str) -> list[FakeJob]:
        return [j for j in self.jobs if not j.removed and j.name == name]

    async def run_all_once(self, context: Any | None = None) -> None:
        for job in list(self.jobs):
            if job.removed:
                continue
            ctx = context
            if ctx is None and self._context_factory is not None:
                ctx = self._context_factory(job)
            res = job.callback(ctx)
            if inspect.isawaitable(res):
                await res


class FakeTelegramBot:
    """Offline `context.bot` recording `send_message`, `edit_message_text`, and answers."""

    def __init__(self, transcript: TelegramTranscript) -> None:
        self.transcript = transcript

        async def _send_message(
            chat_id: int,
            text: str,
            parse_mode: str | None = None,
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            msg_id = transcript.alloc_message_id()
            captured = CapturedMessage(
                message_id=msg_id,
                chat_id=chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                buttons=extract_keyboard_buttons(reply_markup),
                kwargs=dict(kwargs),
            )
            transcript.bot_messages.append(captured)
            transcript.timeline.append(captured)
            chat = FakeTelegramChat(id=chat_id)
            bot_user = FakeTelegramUser(id=0, username="amc_finder_bot", first_name="Bot", is_bot=True)
            return FakeTelegramMessage(
                message_id=msg_id,
                text=text,
                chat=chat,
                from_user=bot_user,
                transcript=transcript,
            )

        async def _edit_message_text(
            text: str,
            chat_id: int | None = None,
            message_id: int | None = None,
            parse_mode: str | None = None,
            reply_markup: Any = None,
            **kwargs: Any,
        ) -> FakeTelegramMessage:
            resolved_chat_id = 0 if chat_id is None else chat_id
            resolved_message_id = 0 if message_id is None else message_id
            captured = CapturedMessage(
                message_id=resolved_message_id,
                chat_id=resolved_chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                buttons=extract_keyboard_buttons(reply_markup),
                kwargs=dict(kwargs),
            )
            transcript.edits.append(captured)
            transcript.timeline.append(captured)
            chat = FakeTelegramChat(id=resolved_chat_id)
            bot_user = FakeTelegramUser(
                id=0, username="amc_finder_bot", first_name="Bot", is_bot=True
            )
            return FakeTelegramMessage(
                message_id=resolved_message_id,
                text=text,
                chat=chat,
                from_user=bot_user,
                transcript=transcript,
            )

        async def _answer_callback_query(
            callback_query_id: str,
            text: str | None = None,
            show_alert: bool = False,
            **kwargs: Any,
        ) -> bool:
            transcript.callback_answers.append(
                {
                    "callback_query_id": callback_query_id,
                    "text": text,
                    "show_alert": show_alert,
                    **kwargs,
                }
            )
            return True

        async def _get_me() -> FakeTelegramUser:
            return FakeTelegramUser(
                id=0,
                username="amc_finder_bot",
                first_name="NYC AMC Finder",
                is_bot=True,
            )

        self.send_message = AsyncMock(side_effect=_send_message)
        self.edit_message_text = AsyncMock(side_effect=_edit_message_text)
        self.answer_callback_query = AsyncMock(side_effect=_answer_callback_query)
        self.get_me = AsyncMock(side_effect=_get_me)


class FakeTelegramContext:
    """Duck-typed `ContextTypes.DEFAULT_TYPE` with offline `bot`, `args`, `job_queue`."""

    def __init__(
        self,
        *,
        args: list[str] | None = None,
        user_data: dict[str, Any] | None = None,
        chat_data: dict[str, Any] | None = None,
        bot_data: dict[str, Any] | None = None,
        transcript: TelegramTranscript | None = None,
        job: FakeJob | None = None,
    ) -> None:
        self.transcript = transcript if transcript is not None else TelegramTranscript()
        self.args = list(args) if args is not None else []
        self.user_data = user_data if user_data is not None else {}
        self.chat_data = chat_data if chat_data is not None else {}
        self.bot_data = bot_data if bot_data is not None else {}
        self.bot = FakeTelegramBot(self.transcript)
        self.job = job
        self.job_queue = FakeJobQueue(
            context_factory=lambda j: FakeTelegramContext(
                args=[],
                user_data=self.user_data,
                chat_data=self.chat_data,
                bot_data=self.bot_data,
                transcript=self.transcript,
                job=j,
            )
        )


def _derive_command_args(text: str | None) -> list[str]:
    if not text or not text.strip().startswith("/"):
        return []
    try:
        tokens = shlex.split(text.strip())
    except ValueError:
        tokens = text.strip().split()
    return tokens[1:] if len(tokens) > 1 else []


def make_telegram_update(
    user_id: int,
    text: str | None = None,
    callback_data: str | None = None,
    *,
    chat_id: int | None = None,
    message_id: int = 100,
    update_id: int = 1,
    username: str = "test_user",
    transcript: TelegramTranscript | None = None,
) -> FakeTelegramUpdate:
    """Build an offline mocked Telegram `Update` capturing all outbound messages."""
    active_transcript = transcript if transcript is not None else TelegramTranscript()
    user = FakeTelegramUser(id=user_id, username=username, first_name="Test", is_bot=False)
    chat = FakeTelegramChat(id=chat_id if chat_id is not None else user_id, type="private")

    if callback_data is not None:
        orig_msg = FakeTelegramMessage(
            message_id=message_id,
            text=text or "",
            chat=chat,
            from_user=user,
            transcript=active_transcript,
        )
        cb_query = FakeCallbackQuery(
            id=f"cb-{message_id}",
            from_user=user,
            data=callback_data,
            message=orig_msg,
            transcript=active_transcript,
        )
        return FakeTelegramUpdate(
            update_id=update_id,
            effective_user=user,
            effective_chat=chat,
            message=None,
            callback_query=cb_query,
            effective_message=orig_msg,
            transcript=active_transcript,
        )

    msg = FakeTelegramMessage(
        message_id=message_id,
        text=text or "",
        chat=chat,
        from_user=user,
        transcript=active_transcript,
    )
    return FakeTelegramUpdate(
        update_id=update_id,
        effective_user=user,
        effective_chat=chat,
        message=msg,
        callback_query=None,
        effective_message=msg,
        transcript=active_transcript,
    )


def make_telegram_context(
    *,
    args: list[str] | None = None,
    text: str | None = None,
    user_data: dict[str, Any] | None = None,
    chat_data: dict[str, Any] | None = None,
    bot_data: dict[str, Any] | None = None,
    transcript: TelegramTranscript | None = None,
    update: FakeTelegramUpdate | None = None,
) -> FakeTelegramContext:
    """Build an offline mocked Telegram `Context` sharing `update.transcript` when given."""
    resolved_transcript = transcript
    if resolved_transcript is None and update is not None:
        resolved_transcript = update.transcript
    if resolved_transcript is None:
        resolved_transcript = TelegramTranscript()

    resolved_args = args
    if resolved_args is None:
        source_text = text
        if source_text is None and update is not None and update.message is not None:
            source_text = update.message.text
        resolved_args = _derive_command_args(source_text)

    return FakeTelegramContext(
        args=resolved_args,
        user_data=user_data,
        chat_data=chat_data,
        bot_data=bot_data,
        transcript=resolved_transcript,
    )


@pytest.fixture
def telegram_transcript() -> TelegramTranscript:
    """Pytest fixture providing a fresh `TelegramTranscript`."""
    return TelegramTranscript()


@pytest.fixture
def telegram_update_factory(
    telegram_transcript: TelegramTranscript,
) -> Callable[..., FakeTelegramUpdate]:
    """Pytest fixture providing `make_telegram_update` bound to `telegram_transcript` by default."""

    def _factory(
        user_id: int,
        text: str | None = None,
        callback_data: str | None = None,
        *,
        chat_id: int | None = None,
        message_id: int = 100,
        update_id: int = 1,
        username: str = "test_user",
        transcript: TelegramTranscript | None = None,
    ) -> FakeTelegramUpdate:
        return make_telegram_update(
            user_id=user_id,
            text=text,
            callback_data=callback_data,
            chat_id=chat_id,
            message_id=message_id,
            update_id=update_id,
            username=username,
            transcript=transcript if transcript is not None else telegram_transcript,
        )

    return _factory


@pytest.fixture
def telegram_context_factory(
    telegram_transcript: TelegramTranscript,
) -> Callable[..., FakeTelegramContext]:
    """Pytest fixture providing `make_telegram_context` bound to `telegram_transcript` by default."""

    def _factory(
        *,
        args: list[str] | None = None,
        text: str | None = None,
        user_data: dict[str, Any] | None = None,
        chat_data: dict[str, Any] | None = None,
        bot_data: dict[str, Any] | None = None,
        transcript: TelegramTranscript | None = None,
        update: FakeTelegramUpdate | None = None,
    ) -> FakeTelegramContext:
        return make_telegram_context(
            args=args,
            text=text,
            user_data=user_data,
            chat_data=chat_data,
            bot_data=bot_data,
            transcript=(
                transcript
                if transcript is not None
                else (update.transcript if update is not None else telegram_transcript)
            ),
            update=update,
        )

    return _factory


# ---------------------------------------------------------------------------
# Fixture/Factory #9: OfflineCliRunner
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class OfflineCliResult:
    exit_code: int
    stdout: str
    stderr: str
    clean_stdout: str
    exception: BaseException | None = None


class OfflineCliRunner:
    """Wraps `typer.testing.CliRunner` with `isolated_settings` and stub injection."""

    def __init__(
        self,
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self.settings = settings
        self._monkeypatch = monkeypatch

    def invoke(
        self,
        args: Sequence[str],
        *,
        showtime_provider: Any = None,
        seatmap_fetcher: Any = None,
        orchestrator: Any = None,
        cache_store: Any = None,
        sleep_fn: Callable[[float], Any] | None = None,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        catch_exceptions: bool = False,
    ) -> OfflineCliResult:
        import importlib

        from typer.testing import CliRunner

        import src.config as config_mod

        cli_mod = importlib.import_module("src.interfaces.cli")
        app = getattr(cli_mod, "app")

        merged_env: dict[str, str] = {
            "COLUMNS": "140",
            "LINES": "40",
            "NO_COLOR": "1",
            "TERM": "dumb",
            "AMC_DB_PATH": str(self.settings.db_path),
            "AMC_DEAD_LETTER_DIR": str(self.settings.dead_letter_dir),
            "AMC_BROWSER_PROFILE_DIR": str(self.settings.browser_profile_dir),
            "AMC_REGISTRY_PATH": str(self.settings.registry_path),
            "TELEGRAM_BOT_TOKEN": str(self.settings.telegram_bot_token or "test-token"),
            "ALLOWED_TELEGRAM_USER_ID": str(
                self.settings.allowed_telegram_user_id or 123456789
            ),
        }
        if env:
            merged_env.update(env)

        with self._monkeypatch.context() as mp:
            mp.setattr(config_mod, "load_settings", lambda *a, **kw: self.settings, raising=False)
            if hasattr(cli_mod, "load_settings"):
                mp.setattr(cli_mod, "load_settings", lambda *a, **kw: self.settings, raising=False)

            if showtime_provider is not None:
                for attr in ("showtime_provider_factory", "default_showtime_provider"):
                    if hasattr(cli_mod, attr):
                        mp.setattr(cli_mod, attr, lambda *a, **kw: showtime_provider)
                if hasattr(cli_mod, "showtime_provider"):
                    mp.setattr(cli_mod, "showtime_provider", showtime_provider)

            if seatmap_fetcher is not None:
                if hasattr(cli_mod, "seatmap_fetcher_factory"):
                    factory_target = (
                        seatmap_fetcher
                        if callable(seatmap_fetcher)
                        else (lambda *a, **kw: seatmap_fetcher)
                    )
                    mp.setattr(cli_mod, "seatmap_fetcher_factory", factory_target)
                if hasattr(cli_mod, "stream_seat_maps"):
                    if not isinstance(seatmap_fetcher, type) and hasattr(
                        seatmap_fetcher, "stream"
                    ):
                        stream_target = seatmap_fetcher.stream
                    elif inspect.isasyncgenfunction(seatmap_fetcher):
                        stream_target = seatmap_fetcher
                    elif callable(seatmap_fetcher):
                        async def _stream_proxy(*a: Any, **kw: Any) -> AsyncIterator[Any]:
                            try:
                                inst = seatmap_fetcher()
                            except TypeError:
                                inst = seatmap_fetcher(*a, **kw)
                            if inspect.isawaitable(inst):
                                inst = await inst
                            if hasattr(inst, "stream"):
                                async for item in inst.stream(*a, **kw):
                                    yield item
                            elif hasattr(inst, "__aiter__"):
                                async for item in inst:
                                    yield item
                            elif callable(inst):
                                sub = inst(*a, **kw)
                                if inspect.isawaitable(sub):
                                    sub = await sub
                                if hasattr(sub, "__aiter__"):
                                    async for item in sub:
                                        yield item
                                else:
                                    for item in sub:
                                        yield item
                            else:
                                for item in inst:
                                    yield item

                        stream_target = _stream_proxy
                    else:
                        stream_target = None
                    if stream_target is not None:
                        mp.setattr(cli_mod, "stream_seat_maps", stream_target)

            if orchestrator is not None:
                for attr in ("orchestrator_factory", "create_orchestrator", "build_orchestrator"):
                    if hasattr(cli_mod, attr):
                        mp.setattr(cli_mod, attr, lambda *a, **kw: orchestrator)
                if hasattr(cli_mod, "Orchestrator"):
                    mp.setattr(cli_mod, "Orchestrator", lambda *a, **kw: orchestrator)

            if cache_store is not None:
                if hasattr(cli_mod, "cache_store_factory"):
                    mp.setattr(cli_mod, "cache_store_factory", lambda *a, **kw: cache_store)
                if hasattr(cli_mod, "CacheStore"):
                    mp.setattr(cli_mod, "CacheStore", lambda *a, **kw: cache_store)

            if sleep_fn is not None:
                for attr in ("sleep_fn", "asyncio_sleep"):
                    if hasattr(cli_mod, attr):
                        mp.setattr(cli_mod, attr, sleep_fn)
                mp.setattr(asyncio, "sleep", sleep_fn)

            runner = CliRunner()
            result = runner.invoke(
                app,
                list(args),
                env=merged_env,
                input=input_text,
                catch_exceptions=catch_exceptions,
            )

        raw_stdout = result.stdout or ""
        raw_stderr = getattr(result, "stderr", "") or ""
        clean_stdout = _ANSI_ESCAPE_RE.sub("", raw_stdout)
        return OfflineCliResult(
            exit_code=result.exit_code,
            stdout=raw_stdout,
            stderr=raw_stderr,
            clean_stdout=clean_stdout,
            exception=result.exception,
        )


@pytest.fixture
def cli_runner(
    isolated_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> OfflineCliRunner:
    """Pytest fixture providing an `OfflineCliRunner` bound to `isolated_settings`."""
    return OfflineCliRunner(settings=isolated_settings, monkeypatch=monkeypatch)
