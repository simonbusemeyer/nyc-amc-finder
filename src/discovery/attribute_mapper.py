from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from src.models.schemas import FormatEnum, SeatingEnum

DEFAULT_ATTRIBUTES_DEAD_LETTER_PATH = Path("data/dead_letter/attributes.log")

_BENIGN_COMPACT_TOKENS = frozenset({"none", "null", "na"})

_EXACT_FORMAT_MAP: dict[str, tuple[FormatEnum, tuple[str, ...]]] = {
    "imax70mm": (FormatEnum.IMAX_70MM, ()),
    "70mmimax": (FormatEnum.IMAX_70MM, ()),
    "imax70mmfilm": (FormatEnum.IMAX_70MM, ()),
    "imaxwithlaseratamc": (FormatEnum.IMAX_LASER, ()),
    "imaxwithlaser": (FormatEnum.IMAX_LASER, ()),
    "imaxlaser": (FormatEnum.IMAX_LASER, ()),
    "imaxlaseratamc": (FormatEnum.IMAX_LASER, ()),
    "imaxwithlaser3d": (FormatEnum.IMAX_LASER, ("3D",)),
    "imaxlaser3d": (FormatEnum.IMAX_LASER, ("3D",)),
    "imax": (FormatEnum.IMAX, ()),
    "imaxatamc": (FormatEnum.IMAX, ()),
    "imax3d": (FormatEnum.IMAX, ("3D",)),
    "imax3datamc": (FormatEnum.IMAX, ("3D",)),
    "dolbycinemaatamcprime": (FormatEnum.DOLBY, ()),
    "dolbycinemaatamc": (FormatEnum.DOLBY, ()),
    "dolbycinema": (FormatEnum.DOLBY, ()),
    "dolby": (FormatEnum.DOLBY, ()),
    "dolbyvision": (FormatEnum.DOLBY, ()),
    "dolbyatmos": (FormatEnum.DOLBY, ()),
    "amcprime": (FormatEnum.PRIME, ()),
    "primeatamc": (FormatEnum.PRIME, ()),
    "prime": (FormatEnum.PRIME, ()),
    "xl": (FormatEnum.XL, ()),
    "xlatamc": (FormatEnum.XL, ()),
    "amcxl": (FormatEnum.XL, ()),
    "screenx": (FormatEnum.SCREENX, ()),
    "screenxatamc": (FormatEnum.SCREENX, ()),
    "laseratamc": (FormatEnum.LASER, ()),
    "laser": (FormatEnum.LASER, ()),
    "laserprojection": (FormatEnum.LASER, ()),
    "reald3d": (FormatEnum.REALD_3D, ()),
    "reald3datamc": (FormatEnum.REALD_3D, ()),
    "3d": (FormatEnum.REALD_3D, ()),
    "standard": (FormatEnum.STANDARD, ()),
    "standardformat": (FormatEnum.STANDARD, ()),
    "digital": (FormatEnum.STANDARD, ()),
    "digitalprojection": (FormatEnum.STANDARD, ()),
}

_EXACT_SEATING_MAP: dict[str, SeatingEnum] = {
    "reclinerseating": SeatingEnum.RECLINER,
    "amcsignaturerecliners": SeatingEnum.RECLINER,
    "signaturerecliners": SeatingEnum.RECLINER,
    "heatedsignaturerecliners": SeatingEnum.RECLINER,
    "heatedamcsignaturerecliners": SeatingEnum.RECLINER,
    "recliner": SeatingEnum.RECLINER,
    "recliners": SeatingEnum.RECLINER,
    "amcclubrockers": SeatingEnum.CLUB_ROCKER,
    "clubrockers": SeatingEnum.CLUB_ROCKER,
    "clubrocker": SeatingEnum.CLUB_ROCKER,
    "plushrockers": SeatingEnum.CLUB_ROCKER,
    "plushrocker": SeatingEnum.CLUB_ROCKER,
    "rockers": SeatingEnum.CLUB_ROCKER,
    "reservedseating": SeatingEnum.RESERVED,
    "reserved": SeatingEnum.RESERVED,
}

_EXACT_AMENITY_MAP: dict[str, str] = {
    "opencaption": "OPEN_CAPTION",
    "opencaptions": "OPEN_CAPTION",
    "opencaptiononscreensubtitles": "OPEN_CAPTION",
    "opencaptioned": "OPEN_CAPTION",
    "closedcaption": "CLOSED_CAPTION",
    "closedcaptions": "CLOSED_CAPTION",
    "closedcaptioned": "CLOSED_CAPTION",
    "descriptivevideo": "AUDIO_DESCRIPTION",
    "audiodescription": "AUDIO_DESCRIPTION",
    "descriptivenarration": "AUDIO_DESCRIPTION",
    "amcartisanfilms": "ARTISAN_FILMS",
    "artisanfilms": "ARTISAN_FILMS",
    "sensoryfriendly": "SENSORY_FRIENDLY",
    "sensoryfriendlyfilms": "SENSORY_FRIENDLY",
}

_RE_IMAX_70MM = re.compile(r"^imax.*70mm")
_RE_IMAX_LASER_3D = re.compile(r"^imax.*(?:laser.*3d|3d.*laser)")
_RE_IMAX_LASER = re.compile(r"^imax.*laser")
_RE_IMAX_3D = re.compile(r"^imax.*3d")
_RE_IMAX = re.compile(r"\bimax\b")
_RE_70MM = re.compile(r"\b70\s*mm\b")
_RE_3D = re.compile(r"\b3d\b")
_RE_DOLBY = re.compile(r"\bdolby\b")
_RE_PRIME = re.compile(r"\bprime\b")
_RE_SCREENX = re.compile(r"\bscreen\s*x\b")
_RE_XL = re.compile(r"\bxl\b")
_RE_REALD = re.compile(r"\breald\b")
_RE_LASER = re.compile(r"\blaser\b")
_RE_RECLINER = re.compile(r"\brecliner")
_RE_ROCKER = re.compile(r"\b(?:club|plush)\s*rocker")
_RE_RESERVED = re.compile(r"\breserved\s*seating\b")
_RE_OPEN_CAPTION = re.compile(r"\bopen\s*caption")
_RE_CLOSED_CAPTION = re.compile(r"\bclosed\s*caption")
_RE_AUDIO_DESC = re.compile(r"\b(?:audio\s*description|descriptive\s*video)\b")
_RE_ARTISAN = re.compile(r"\bartisan\s*films?\b")
_RE_SUBTITLE_COMPACT = re.compile(r"^[a-z]+subtitle(?:s)?$")
_RE_SUBTITLE_CLEANED = re.compile(r"\b(?:with\s+)?[a-z]+\s+subtitles?\b|\bdubbed\b")


class AttributeResult(BaseModel):
    formats: list[FormatEnum] = Field(default_factory=list)
    seating: list[SeatingEnum] = Field(default_factory=list)
    amenities: list[str] = Field(default_factory=list)
    unrecognized: list[str] = Field(default_factory=list)


def normalize_attributes(
    raw_labels: Sequence[str],
    context: str = "",
    dead_letter_path: Path | None = DEFAULT_ATTRIBUTES_DEAD_LETTER_PATH,
) -> AttributeResult:
    """Normalize raw AMC attribute codes and labels into typed enums and amenities."""
    formats: list[FormatEnum] = []
    seating: list[SeatingEnum] = []
    amenities: list[str] = []
    unrecognized: list[str] = []

    for raw in raw_labels:
        if not isinstance(raw, str):
            continue
        stripped = raw.strip()
        if not stripped:
            continue

        cleaned = re.sub(r"\s+", " ", stripped.casefold())
        compact = re.sub(r"[^a-z0-9]", "", cleaned)
        if not compact or compact in _BENIGN_COMPACT_TOKENS:
            continue

        if compact in _EXACT_FORMAT_MAP:
            fmt, extra_amenities = _EXACT_FORMAT_MAP[compact]
            formats.append(fmt)
            amenities.extend(extra_amenities)
        elif compact in _EXACT_SEATING_MAP:
            seating.append(_EXACT_SEATING_MAP[compact])
        elif compact in _EXACT_AMENITY_MAP:
            amenities.append(_EXACT_AMENITY_MAP[compact])
        elif _RE_IMAX_70MM.search(compact):
            formats.append(FormatEnum.IMAX_70MM)
        elif _RE_IMAX_LASER_3D.search(compact):
            formats.append(FormatEnum.IMAX_LASER)
            amenities.append("3D")
        elif _RE_IMAX_LASER.search(compact):
            formats.append(FormatEnum.IMAX_LASER)
        elif _RE_IMAX_3D.search(compact):
            formats.append(FormatEnum.IMAX)
            amenities.append("3D")
        elif _RE_IMAX.search(cleaned):
            if _RE_70MM.search(cleaned) or "70mm" in compact:
                formats.append(FormatEnum.IMAX_70MM)
            elif _RE_LASER.search(cleaned) and _RE_3D.search(cleaned):
                formats.append(FormatEnum.IMAX_LASER)
                amenities.append("3D")
            elif _RE_LASER.search(cleaned):
                formats.append(FormatEnum.IMAX_LASER)
            elif _RE_3D.search(cleaned):
                formats.append(FormatEnum.IMAX)
                amenities.append("3D")
            else:
                formats.append(FormatEnum.IMAX)
        elif _RE_DOLBY.search(cleaned):
            formats.append(FormatEnum.DOLBY)
        elif _RE_PRIME.search(cleaned):
            formats.append(FormatEnum.PRIME)
        elif _RE_SCREENX.search(cleaned):
            formats.append(FormatEnum.SCREENX)
        elif _RE_XL.search(cleaned):
            formats.append(FormatEnum.XL)
        elif _RE_REALD.search(cleaned):
            formats.append(FormatEnum.REALD_3D)
        elif _RE_LASER.search(cleaned):
            formats.append(FormatEnum.LASER)
        elif _RE_RECLINER.search(cleaned):
            seating.append(SeatingEnum.RECLINER)
        elif _RE_ROCKER.search(cleaned):
            seating.append(SeatingEnum.CLUB_ROCKER)
        elif _RE_RESERVED.search(cleaned):
            seating.append(SeatingEnum.RESERVED)
        elif _RE_OPEN_CAPTION.search(cleaned):
            amenities.append("OPEN_CAPTION")
        elif _RE_CLOSED_CAPTION.search(cleaned):
            amenities.append("CLOSED_CAPTION")
        elif _RE_AUDIO_DESC.search(cleaned):
            amenities.append("AUDIO_DESCRIPTION")
        elif _RE_ARTISAN.search(cleaned):
            amenities.append("ARTISAN_FILMS")
        elif _RE_SUBTITLE_COMPACT.search(compact) or _RE_SUBTITLE_CLEANED.search(cleaned):
            amenities.append(f"SUBTITLE:{compact}")
        else:
            unrecognized.append(stripped)

    dedup_formats = list(dict.fromkeys(formats))
    dedup_seating = list(dict.fromkeys(seating))
    dedup_amenities = list(dict.fromkeys(amenities))
    dedup_unrecognized = list(dict.fromkeys(unrecognized))

    if dedup_unrecognized:
        target_path = (
            DEFAULT_ATTRIBUTES_DEAD_LETTER_PATH if dead_letter_path is None else dead_letter_path
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with target_path.open("a", encoding="utf-8") as handle:
            for label in dedup_unrecognized:
                entry = {
                    "timestamp_utc": ts_utc,
                    "context": context,
                    "raw_label": label,
                }
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return AttributeResult(
        formats=dedup_formats,
        seating=dedup_seating,
        amenities=dedup_amenities,
        unrecognized=dedup_unrecognized,
    )
