"""Shared CLI and Telegram query/argument parsing helpers."""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal

from src.models.schemas import NY_TZ, FormatEnum, SeatingEnum, ShowtimeQuery

_FORMAT_ALIASES: dict[str, FormatEnum] = {
    "imax70mm": FormatEnum.IMAX_70MM,
    "imax_70mm": FormatEnum.IMAX_70MM,
    "70mm": FormatEnum.IMAX_70MM,
    "imaxlaser": FormatEnum.IMAX_LASER,
    "imax_laser": FormatEnum.IMAX_LASER,
    "imaxwithlaseratamc": FormatEnum.IMAX_LASER,
    "imax": FormatEnum.IMAX,
    "dolby": FormatEnum.DOLBY,
    "dolbycinema": FormatEnum.DOLBY,
    "prime": FormatEnum.PRIME,
    "amcprime": FormatEnum.PRIME,
    "xl": FormatEnum.XL,
    "laser": FormatEnum.LASER,
    "laseratamc": FormatEnum.LASER,
    "reald3d": FormatEnum.REALD_3D,
    "reald_3d": FormatEnum.REALD_3D,
    "3d": FormatEnum.REALD_3D,
    "screenx": FormatEnum.SCREENX,
    "standard": FormatEnum.STANDARD,
}

_SEATING_ALIASES: dict[str, SeatingEnum] = {
    "recliner": SeatingEnum.RECLINER,
    "recliners": SeatingEnum.RECLINER,
    "signaturerecliners": SeatingEnum.RECLINER,
    "clubrocker": SeatingEnum.CLUB_ROCKER,
    "club_rocker": SeatingEnum.CLUB_ROCKER,
    "clubrockers": SeatingEnum.CLUB_ROCKER,
    "rocker": SeatingEnum.CLUB_ROCKER,
    "reserved": SeatingEnum.RESERVED,
    "reservedseating": SeatingEnum.RESERVED,
}

_DOW_ALIASES: dict[str, int] = {
    "0": 0,
    "mon": 0,
    "monday": 0,
    "1": 1,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "2": 2,
    "wed": 2,
    "wednesday": 2,
    "3": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "4": 4,
    "fri": 4,
    "friday": 4,
    "5": 5,
    "sat": 5,
    "saturday": 5,
    "6": 6,
    "sun": 6,
    "sunday": 6,
}

_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", re.IGNORECASE)


def split_csv_tokens(values: Sequence[str] | str | None) -> list[str]:
    """Split repeatable or comma-separated CLI/bot tokens while preserving order."""
    if values is None:
        return []
    raw_items = [values] if isinstance(values, str) else list(values)
    tokens: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def parse_format_token(raw: str) -> FormatEnum:
    """Parse a format name or alias into FormatEnum."""
    norm = re.sub(r"[\s-]+", "_", raw.strip().lower())
    compact = norm.replace("_", "")
    if norm in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[norm]
    if compact in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[compact]
    try:
        return FormatEnum(raw.strip().upper())
    except ValueError as exc:
        valid = ", ".join(f.value for f in FormatEnum)
        raise ValueError(f"Unknown format {raw!r}. Expected one of: {valid}") from exc


def parse_seating_token(raw: str) -> SeatingEnum:
    """Parse a seating name or alias into SeatingEnum."""
    norm = re.sub(r"[\s-]+", "_", raw.strip().lower())
    compact = norm.replace("_", "")
    if norm in _SEATING_ALIASES:
        return _SEATING_ALIASES[norm]
    if compact in _SEATING_ALIASES:
        return _SEATING_ALIASES[compact]
    try:
        return SeatingEnum(raw.strip().upper())
    except ValueError as exc:
        valid = ", ".join(s.value for s in SeatingEnum)
        raise ValueError(f"Unknown seating {raw!r}. Expected one of: {valid}") from exc


def parse_dow_tokens(values: Sequence[str] | str | None) -> list[int] | None:
    """Parse weekday integers (0-6) or names (mon..sun) into sorted weekday ints."""
    tokens = split_csv_tokens(values)
    if not tokens:
        return None
    days: list[int] = []
    for tok in tokens:
        key = tok.strip().lower()
        if key not in _DOW_ALIASES:
            raise ValueError(
                f"Invalid day of week {tok!r}. Use 0-6 or mon/tue/wed/thu/fri/sat/sun."
            )
        days.append(_DOW_ALIASES[key])
    return sorted(set(days))


def parse_single_time(raw: str) -> time:
    """Parse 24h ('19:30', '19') or 12h ('7pm', '7:30pm') into a time object."""
    m = _TIME_RE.match(raw)
    if not m:
        raise ValueError(f"Invalid time {raw!r}. Expected HH:MM or 7:30pm.")
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = m.group(3).lower() if m.group(3) else None

    if minute < 0 or minute > 59:
        raise ValueError(f"Invalid minute in time {raw!r}.")
    if ampm is not None:
        if hour < 1 or hour > 12:
            raise ValueError(f"Invalid 12-hour clock value in {raw!r}.")
        if ampm == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif hour < 0 or hour > 23:
        raise ValueError(f"Invalid 24-hour clock value in {raw!r}.")

    return time(hour=hour, minute=minute)


def parse_time_window(raw: str) -> tuple[time, time]:
    """Parse a 'START-END' time window (e.g. '18:00-22:30' or '6pm-10:30pm')."""
    text = raw.strip()
    if "-" not in text:
        raise ValueError(
            f"Invalid time window {raw!r}. Expected START-END (e.g. 18:00-22:30)."
        )
    parts = text.split("-", 1)
    start_t = parse_single_time(parts[0])
    end_t = parse_single_time(parts[1])
    if start_t >= end_t:
        raise ValueError("Time window start must be strictly before end (no midnight wrap).")
    return (start_t, end_t)


def parse_date_arg(raw: str, *, today_ny: date | None = None) -> date:
    """Parse YYYY-MM-DD, 'today', or 'tomorrow' in America/New_York."""
    ref = today_ny or datetime.now(NY_TZ).date()
    cleaned = raw.strip().lower()
    if cleaned == "today":
        return ref
    if cleaned == "tomorrow":
        return ref + timedelta(days=1)
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid date {raw!r}. Expected YYYY-MM-DD, 'today', or 'tomorrow'."
        ) from exc


def parse_group_by(raw: str) -> Literal["rank", "date", "both"]:
    """Validate and normalize group_by mode."""
    cleaned = raw.strip().lower()
    if cleaned not in ("rank", "date", "both"):
        raise ValueError(f"Invalid group_by {raw!r}. Expected rank, date, or both.")
    return cleaned  # type: ignore[return-value]


@dataclass(slots=True)
class ParsedBotCommand:
    query: ShowtimeQuery
    fresh: bool = False
    fresh_showtimes: bool = False
    interval_minutes: int = 15
    unicode_blocks: bool = True
    heatmap_limit: int = 3
    compact: bool = False


def _split_tokens_for_bot(raw: Sequence[str] | str) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            return shlex.split(text)
        except ValueError:
            return text.split()
    return [str(x) for x in raw if str(x).strip()]


def parse_bot_query_args(
    args_or_text: Sequence[str] | str,
    *,
    today_ny: date | None = None,
) -> ParsedBotCommand:
    """Parse `/find` or `/watch` arguments into a validated ShowtimeQuery and options."""
    tokens = _split_tokens_for_bot(args_or_text)
    if not tokens:
        raise ValueError("Please provide a movie title (e.g. /find \"Dune: Part Two\").")

    ref_today = today_ny or datetime.now(NY_TZ).date()
    start_d: date | None = None
    end_d: date | None = None
    days_span: int | None = None
    dow_raw: list[str] = []
    time_win: tuple[time, time] | None = None
    boroughs: list[str] = []
    theaters: list[str] = []
    formats: list[FormatEnum] = []
    seating: list[SeatingEnum] = []
    filter_mode: Literal["ANY_MATCH", "STRICT_ALL"] = "ANY_MATCH"
    party_size = 1
    min_score = 75.0
    exclude_accessible = True
    group_by: Literal["rank", "date", "both"] = "rank"
    max_fetches = 40
    fresh = False
    fresh_showtimes = False
    interval_minutes = 15
    unicode_blocks = True
    heatmap_limit = 3
    compact = False
    movie_parts: list[str] = []

    def _next_val(idx: int, flag: str) -> tuple[str, int]:
        if idx + 1 >= len(tokens):
            raise ValueError(f"Missing value after {flag}")
        return tokens[idx + 1], idx + 2

    def _apply_kv(key: str, val: str) -> None:
        nonlocal start_d, end_d, days_span, time_win, filter_mode
        nonlocal party_size, min_score, exclude_accessible, group_by
        nonlocal max_fetches, fresh, fresh_showtimes, interval_minutes, unicode_blocks
        nonlocal heatmap_limit, compact

        k = key.strip().lower().lstrip("-")
        if k in {"date", "d"}:
            d = parse_date_arg(val, today_ny=ref_today)
            start_d = d
            end_d = d
        elif k in {"start", "start-date", "start_date", "from"}:
            start_d = parse_date_arg(val, today_ny=ref_today)
        elif k in {"end", "end-date", "end_date", "to"}:
            end_d = parse_date_arg(val, today_ny=ref_today)
        elif k == "days":
            days_span = int(val)
            if days_span < 1 or days_span > 14:
                raise ValueError("days must be between 1 and 14")
        elif k in {"dow", "days-of-week", "days_of_week"}:
            dow_raw.append(val)
        elif k in {"window", "time", "time-window", "time_window"}:
            time_win = parse_time_window(val)
        elif k in {"borough", "boroughs", "b"}:
            boroughs.extend(split_csv_tokens(val))
        elif k in {"theater", "theaters", "t"}:
            theaters.extend(split_csv_tokens(val))
        elif k in {"format", "formats", "fmt", "f"}:
            for item in split_csv_tokens(val):
                formats.append(parse_format_token(item))
        elif k in {"seating", "seat", "s"}:
            for item in split_csv_tokens(val):
                seating.append(parse_seating_token(item))
        elif k in {"filter-mode", "filter_mode", "mode"}:
            upper = val.strip().upper()
            if upper not in ("ANY_MATCH", "STRICT_ALL"):
                raise ValueError("filter_mode must be ANY_MATCH or STRICT_ALL")
            filter_mode = upper  # type: ignore[assignment]
        elif k in {"party", "party-size", "party_size", "p", "seats"}:
            party_size = int(val)
        elif k in {"min-score", "min_score", "score", "min", "m"}:
            min_score = float(val)
        elif k in {"group", "group-by", "group_by", "g"}:
            group_by = parse_group_by(val)
        elif k in {"max-fetches", "max_fetches", "max-seat-fetches", "max_seat_fetches"}:
            max_fetches = int(val)
        elif k in {"interval", "every"}:
            interval_minutes = max(1, int(val))
        elif k in {"include-accessible", "include_accessible"}:
            exclude_accessible = val.strip().lower() not in {"1", "true", "yes"}
        elif k in {"exclude-accessible", "exclude_accessible"}:
            exclude_accessible = val.strip().lower() in {"1", "true", "yes"}
        elif k == "ascii":
            unicode_blocks = val.strip().lower() not in {"1", "true", "yes"}
        elif k in {"heatmaps", "heatmap-limit", "heatmap_limit"}:
            heatmap_limit = max(0, int(val))
        elif k == "compact":
            compact = val.strip().lower() in {"1", "true", "yes"}
        elif k == "fresh":
            fresh = val.strip().lower() in {"1", "true", "yes"}
        elif k in {"fresh-showtimes", "fresh_showtimes"}:
            fresh_showtimes = val.strip().lower() in {"1", "true", "yes"}
        else:
            raise ValueError(f"Unknown option: {key}")

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in {"--strict", "-strict"}:
            filter_mode = "STRICT_ALL"
            i += 1
        elif tok == "--fresh":
            fresh = True
            i += 1
        elif tok in {"--fresh-showtimes", "--fresh_showtimes"}:
            fresh_showtimes = True
            i += 1
        elif tok in {"--include-accessible", "--include_accessible"}:
            exclude_accessible = False
            i += 1
        elif tok == "--ascii":
            unicode_blocks = False
            i += 1
        elif tok in {"--no-maps", "--nomaps", "--no-heatmaps"}:
            heatmap_limit = 0
            i += 1
        elif tok == "--compact":
            compact = True
            i += 1
        elif tok.startswith("--") and "=" in tok:
            flag, val = tok.split("=", 1)
            _apply_kv(flag, val)
            i += 1
        elif tok.startswith("-"):
            val, i = _next_val(i, tok)
            _apply_kv(tok, val)
        elif "=" in tok and tok.split("=", 1)[0].strip().lower() in {
            "date",
            "d",
            "start",
            "end",
            "days",
            "dow",
            "window",
            "time",
            "borough",
            "boroughs",
            "theater",
            "theaters",
            "format",
            "formats",
            "fmt",
            "seating",
            "seat",
            "mode",
            "party",
            "score",
            "min",
            "min_score",
            "group",
            "interval",
            "max_fetches",
            "heatmaps",
            "heatmap_limit",
            "compact",
            "fresh",
            "fresh_showtimes",
        }:
            k, v = tok.split("=", 1)
            _apply_kv(k, v)
            i += 1
        else:
            movie_parts.append(tok)
            i += 1

    movie_query = " ".join(movie_parts).strip()
    if not movie_query:
        raise ValueError("Movie title is required (e.g. /find \"Dune: Part Two\" --party 2).")

    resolved_start = start_d or ref_today
    if end_d is not None:
        resolved_end = end_d
    elif days_span is not None:
        resolved_end = resolved_start + timedelta(days=days_span - 1)
    else:
        resolved_end = resolved_start

    query = ShowtimeQuery(
        movie_query=movie_query,
        start_date=resolved_start,
        end_date=resolved_end,
        days_of_week=parse_dow_tokens(dow_raw),
        time_window=time_win,
        boroughs=boroughs or None,
        theaters=theaters or None,
        formats=formats,
        seating=seating,
        filter_mode=filter_mode,
        party_size=party_size,
        min_sightline_score=min_score,
        exclude_accessible=exclude_accessible,
        group_by=group_by,
        max_seat_fetches=max_fetches,
    )
    return ParsedBotCommand(
        query=query,
        fresh=fresh,
        fresh_showtimes=fresh_showtimes,
        interval_minutes=interval_minutes,
        unicode_blocks=unicode_blocks,
        heatmap_limit=heatmap_limit,
        compact=compact,
    )


__all__ = [
    "ParsedBotCommand",
    "parse_bot_query_args",
    "parse_date_arg",
    "parse_dow_tokens",
    "parse_format_token",
    "parse_group_by",
    "parse_seating_token",
    "parse_single_time",
    "parse_time_window",
    "split_csv_tokens",
]
