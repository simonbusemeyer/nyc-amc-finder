from __future__ import annotations

import re
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path

from src.models.schemas import (
    FormatEnum,
    NYCRegistry,
    ShowtimeQuery,
    SightlineParams,
    TheaterCapability,
)

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "nyc_registry.json"

_FORMAT_EXPANSIONS: dict[FormatEnum, frozenset[FormatEnum]] = {
    FormatEnum.IMAX: frozenset({FormatEnum.IMAX, FormatEnum.IMAX_LASER, FormatEnum.IMAX_70MM}),
}


def load_registry(path: Path | str | None = None) -> NYCRegistry:
    """Load and validate the NYC AMC theater registry from disk."""
    target = DEFAULT_REGISTRY_PATH if path is None else Path(path)
    raw_json = target.read_text(encoding="utf-8")
    return NYCRegistry.model_validate_json(raw_json)


def resolve_sightline_params(
    theater_slug: str,
    formats: Sequence[FormatEnum],
    registry: NYCRegistry,
) -> SightlineParams:
    """Resolve room-specific sightline parameters with IMAX <-> IMAX_LASER/IMAX_70MM fallback."""
    return registry.resolve_sightline_params(theater_slug, formats)


def format_matches(requested: FormatEnum, available: AbstractSet[FormatEnum]) -> bool:
    """Check whether a requested format is satisfied by an available format set."""
    if requested == FormatEnum.STANDARD:
        return True
    candidates = _FORMAT_EXPANSIONS.get(requested, frozenset({requested}))
    return bool(candidates & available)


def _norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold())


def _norm_borough(value: str) -> str:
    cleaned = _norm_text(value)
    return "bronx" if cleaned == "the bronx" else cleaned


def _norm_theater_token(value: str) -> str:
    return _norm_text(value).replace(".", "")


def filter_theaters_for_query(
    registry: NYCRegistry,
    query: ShowtimeQuery,
) -> list[TheaterCapability]:
    """Stage 1 static NYC capability pruning (0 network calls)."""
    wanted_boroughs: set[str] | None = None
    if query.boroughs:
        normalized_boroughs = {_norm_borough(b) for b in query.boroughs if b.strip()}
        if normalized_boroughs:
            wanted_boroughs = normalized_boroughs

    wanted_theaters: list[str] | None = None
    if query.theaters:
        tokens = [_norm_theater_token(t) for t in query.theaters if t.strip()]
        if tokens:
            wanted_theaters = tokens

    surviving: list[TheaterCapability] = []
    for theater in registry.theaters:
        if not theater.active:
            continue

        if theater.closing_scheduled is not None and query.start_date > theater.closing_scheduled:
            continue

        if wanted_boroughs is not None and _norm_borough(theater.borough) not in wanted_boroughs:
            continue

        if wanted_theaters is not None:
            slug_norm = _norm_theater_token(theater.slug)
            name_norm = _norm_theater_token(theater.name)
            if not any(
                tok == slug_norm or tok == name_norm or tok in slug_norm or tok in name_norm
                for tok in wanted_theaters
            ):
                continue

        if query.formats or query.seating:
            venue_formats = set(theater.formats)
            venue_seating = set(theater.seating)
            if query.filter_mode == "STRICT_ALL":
                ok_fmt = all(format_matches(f, venue_formats) for f in query.formats)
                ok_seat = all(s in venue_seating for s in query.seating)
                if not (ok_fmt and ok_seat):
                    continue
            else:
                ok_fmt = (
                    any(format_matches(f, venue_formats) for f in query.formats)
                    if query.formats
                    else False
                )
                ok_seat = (
                    any(s in venue_seating for s in query.seating) if query.seating else False
                )
                if not (ok_fmt or ok_seat):
                    continue

        surviving.append(theater)

    return surviving
