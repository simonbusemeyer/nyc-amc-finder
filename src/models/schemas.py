from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timezone
from enum import Enum
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

NY_TZ = ZoneInfo("America/New_York")

_SIGHTLINE_OVERRIDE_FIELDS = frozenset(
    {"r_star", "c_star", "sigma_r", "sigma_c", "r_min", "lambda_front"}
)

_FORMAT_FALLBACK_BONUS: dict[str, float] = {
    "SCREENX": 55.0,
    "STANDARD": 40.0,
}

_CANONICAL_FORMAT_ORDER: dict[str, int] = {
    "IMAX_70MM": 0,
    "DOLBY": 1,
    "IMAX_LASER": 2,
    "IMAX": 3,
    "PRIME": 4,
    "XL": 5,
    "SCREENX": 6,
    "LASER": 7,
    "REALD_3D": 8,
    "STANDARD": 9,
}


class FormatEnum(str, Enum):
    IMAX_70MM = "IMAX_70MM"
    IMAX_LASER = "IMAX_LASER"
    IMAX = "IMAX"
    DOLBY = "DOLBY"
    PRIME = "PRIME"
    XL = "XL"
    LASER = "LASER"
    REALD_3D = "REALD_3D"
    SCREENX = "SCREENX"
    STANDARD = "STANDARD"


class SeatingEnum(str, Enum):
    RECLINER = "RECLINER"
    CLUB_ROCKER = "CLUB_ROCKER"
    RESERVED = "RESERVED"


class SeatStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    SOLD = "SOLD"
    UNAVAILABLE = "UNAVAILABLE"
    WHEELCHAIR = "WHEELCHAIR"
    COMPANION = "COMPANION"
    AISLE_GAP = "AISLE_GAP"


class ShowtimeQuery(BaseModel):
    movie_query: str
    start_date: date
    end_date: date
    days_of_week: list[int] | None = None
    time_window: tuple[time, time] | None = None
    boroughs: list[str] | None = None
    theaters: list[str] | None = None
    formats: list[FormatEnum] = Field(default_factory=list)
    seating: list[SeatingEnum] = Field(default_factory=list)
    filter_mode: Literal["ANY_MATCH", "STRICT_ALL"] = "ANY_MATCH"
    party_size: int = Field(default=1, ge=1)
    min_sightline_score: float = Field(default=75.0, ge=0.0, le=100.0)
    exclude_accessible: bool = True
    group_by: Literal["rank", "date", "both"] = "rank"
    max_seat_fetches: int = Field(default=40, ge=1)

    @field_validator("movie_query")
    @classmethod
    def _validate_movie_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("movie_query must not be empty")
        return stripped

    @field_validator("days_of_week")
    @classmethod
    def _validate_days_of_week(cls, value: list[int] | None) -> list[int] | None:
        if value is None or len(value) == 0:
            return None
        for day in value:
            if day < 0 or day > 6:
                raise ValueError("days_of_week entries must be between 0 (Mon) and 6 (Sun)")
        return sorted(set(value))

    @field_validator("time_window")
    @classmethod
    def _validate_time_window(cls, value: tuple[time, time] | None) -> tuple[time, time] | None:
        if value is None:
            return None
        start_t, end_t = value
        if start_t >= end_t:
            raise ValueError("time_window start must be strictly before end (no midnight wrap)")
        return (start_t, end_t)

    @field_validator("boroughs")
    @classmethod
    def _validate_boroughs(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        deduped: dict[str, str] = {}
        for item in value:
            cleaned = item.strip()
            if cleaned:
                key = cleaned.lower()
                if key not in deduped:
                    deduped[key] = cleaned
        if not deduped:
            return None
        return sorted(deduped.values(), key=str.lower)

    @field_validator("theaters")
    @classmethod
    def _validate_theaters(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = {item.strip().lower() for item in value if item.strip()}
        if not cleaned:
            return None
        return sorted(cleaned)

    @field_validator("formats")
    @classmethod
    def _validate_formats(cls, value: list[FormatEnum]) -> list[FormatEnum]:
        return sorted(set(value), key=lambda f: f.value)

    @field_validator("seating")
    @classmethod
    def _validate_seating(cls, value: list[SeatingEnum]) -> list[SeatingEnum]:
        return sorted(set(value), key=lambda s: s.value)

    @model_validator(mode="after")
    def _validate_date_range(self) -> ShowtimeQuery:
        span = (self.end_date - self.start_date).days
        if span < 0:
            raise ValueError("end_date must be on or after start_date")
        if span > 13:
            raise ValueError("Date range cannot exceed 14 calendar days inclusive")
        return self

    def time_in_window(self, value: time) -> bool:
        if self.time_window is None:
            return True
        return self.time_window[0] <= value <= self.time_window[1]

    def query_hash(self) -> str:
        payload = {
            "movie_query": self.movie_query.strip().lower(),
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "days_of_week": (
                sorted(set(self.days_of_week)) if self.days_of_week is not None else None
            ),
            "time_window": (
                [self.time_window[0].isoformat(), self.time_window[1].isoformat()]
                if self.time_window is not None
                else None
            ),
            "boroughs": (
                sorted({b.strip().lower() for b in self.boroughs})
                if self.boroughs is not None
                else None
            ),
            "theaters": (
                sorted({t.strip().lower() for t in self.theaters})
                if self.theaters is not None
                else None
            ),
            "formats": sorted({f.value for f in self.formats}),
            "seating": sorted({s.value for s in self.seating}),
            "filter_mode": self.filter_mode,
            "party_size": self.party_size,
            "exclude_accessible": self.exclude_accessible,
            "max_seat_fetches": self.max_seat_fetches,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def short_hash(self, length: int = 12) -> str:
        return self.query_hash()[:length]


class SightlineParams(BaseModel):
    r_star: float = Field(default=0.62, ge=0.0, le=1.0)
    c_star: float = Field(default=0.50, ge=0.0, le=1.0)
    sigma_r: float = Field(default=0.22, gt=0.0)
    sigma_c: float = Field(default=0.20, gt=0.0)
    r_min: float = Field(default=0.25, ge=0.0, le=1.0)
    lambda_front: float = Field(default=400.0, ge=0.0)

    def merge(self, override: Mapping[str, float] | SightlineParams | None) -> SightlineParams:
        if override is None:
            return self.model_copy()
        if isinstance(override, SightlineParams):
            return override.model_copy()
        filtered = {k: v for k, v in override.items() if k in _SIGHTLINE_OVERRIDE_FIELDS}
        return SightlineParams.model_validate({**self.model_dump(), **filtered})


class TheaterCapability(BaseModel):
    slug: str
    theater_id: int | None = None
    name: str
    borough: str
    address: str
    showtimes_url: str
    active: bool = True
    closing_scheduled: date | None = None
    formats: list[FormatEnum] = Field(default_factory=list)
    seating: list[SeatingEnum] = Field(default_factory=list)
    amenities: list[str] = Field(default_factory=list)
    sightline_overrides: dict[str, dict[str, float]] = Field(default_factory=dict)
    notes: str = ""


class NYCRegistry(BaseModel):
    schema_version: str
    region: str
    timezone: str = "America/New_York"
    default_sightline_params: SightlineParams
    format_priority_bonus: dict[FormatEnum, float]
    theaters: list[TheaterCapability]

    def get_theater(self, slug: str) -> TheaterCapability | None:
        target = slug.strip().casefold()
        for theater in self.theaters:
            if theater.slug.casefold() == target:
                return theater
        if not target.startswith("amc-"):
            prefixed = f"amc-{target}"
            for theater in self.theaters:
                if theater.slug.casefold() == prefixed:
                    return theater
        else:
            unprefixed = target.removeprefix("amc-")
            for theater in self.theaters:
                t_slug = theater.slug.casefold()
                if t_slug == unprefixed or t_slug.removeprefix("amc-") == unprefixed:
                    return theater
        return None

    def active_theaters(self) -> list[TheaterCapability]:
        return [t for t in self.theaters if t.active]

    def format_bonus_for(self, formats: Sequence[FormatEnum]) -> float:
        if not formats:
            return self.format_priority_bonus.get(FormatEnum.STANDARD, 40.0)
        bonuses: list[float] = []
        for fmt in formats:
            if fmt in self.format_priority_bonus:
                bonuses.append(self.format_priority_bonus[fmt])
            else:
                bonuses.append(_FORMAT_FALLBACK_BONUS.get(fmt.value, 40.0))
        return max(bonuses) if bonuses else 40.0

    def resolve_sightline_params(
        self, theater_slug: str, formats: Sequence[FormatEnum]
    ) -> SightlineParams:
        theater = self.get_theater(theater_slug)
        if theater is None or not formats:
            return self.default_sightline_params.model_copy()

        ordered_formats = sorted(
            formats,
            key=lambda f: (
                -self.format_priority_bonus.get(f, _FORMAT_FALLBACK_BONUS.get(f.value, 0.0)),
                _CANONICAL_FORMAT_ORDER.get(f.value, 99),
            ),
        )

        for fmt in ordered_formats:
            if fmt == FormatEnum.IMAX:
                candidate_keys = ["IMAX", "IMAX_LASER", "IMAX_70MM"]
            elif fmt in (FormatEnum.IMAX_LASER, FormatEnum.IMAX_70MM):
                candidate_keys = [fmt.value, "IMAX"]
            else:
                candidate_keys = [fmt.value]

            for key in candidate_keys:
                override = theater.sightline_overrides.get(key)
                if override is not None:
                    return self.default_sightline_params.merge(override)

        return self.default_sightline_params.model_copy()


def _coerce_utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class ShowtimeCandidate(BaseModel):
    showtime_id: str
    movie_title: str
    movie_slug: str
    movie_id: int | None = None
    theater_slug: str
    theater_name: str
    borough: str
    starts_at_utc: datetime
    starts_at_nyc: datetime
    formats: list[FormatEnum] = Field(default_factory=list)
    seating: list[SeatingEnum] = Field(default_factory=list)
    amenities: list[str] = Field(default_factory=list)
    raw_attributes: list[str] = Field(default_factory=list)
    auditorium: str | None = None
    status: str | None = None
    is_sold_out: bool = False
    discount_matinee_message: str | None = None
    booking_url: str = ""
    priority_score: float = 0.0

    @field_validator("showtime_id", mode="before")
    @classmethod
    def _coerce_showtime_id(cls, value: Any) -> str:
        if isinstance(value, bool) or value is None:
            raise ValueError("showtime_id is required")
        text = str(value).strip()
        if not text:
            raise ValueError("showtime_id must not be empty")
        return text

    @model_validator(mode="before")
    @classmethod
    def _derive_nyc_time_and_booking_url(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        payload = dict(data)

        raw_utc = payload.get("starts_at_utc")
        if raw_utc is not None and payload.get("starts_at_nyc") is None:
            if isinstance(raw_utc, datetime):
                utc_dt = _coerce_utc_datetime(raw_utc)
            elif isinstance(raw_utc, str):
                utc_str = raw_utc.strip()
                if utc_str.endswith(("Z", "z")):
                    utc_str = utc_str[:-1] + "+00:00"
                parsed = datetime.fromisoformat(utc_str)
                utc_dt = _coerce_utc_datetime(parsed)
            else:
                utc_dt = None
            if utc_dt is not None:
                payload["starts_at_utc"] = utc_dt
                payload["starts_at_nyc"] = utc_dt.astimezone(NY_TZ)

        raw_id = payload.get("showtime_id")
        if raw_id is not None and not str(payload.get("booking_url") or "").strip():
            payload["booking_url"] = f"https://www.amctheatres.com/showtimes/{str(raw_id).strip()}/seats"

        return payload

    @field_validator("starts_at_utc")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _coerce_utc_datetime(value)

    @field_validator("starts_at_nyc")
    @classmethod
    def _ensure_nyc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=NY_TZ)
        return value.astimezone(NY_TZ)


RawSeatType = Literal[
    "CanReserve",
    "LoveSeatLeft",
    "LoveSeatRight",
    "Wheelchair",
    "Companion",
    "NotASeat",
]


class RawSeat(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    available: StrictBool
    column: int = Field(ge=0)
    row: int = Field(ge=0)
    name: str
    type: RawSeatType
    seat_tier: str = Field(default="Regular", alias="seatTier")
    should_display: bool = Field(default=True, alias="shouldDisplay")


class SeatingLayout(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    rows: int = Field(ge=1)
    columns: int = Field(ge=1)
    seats: list[RawSeat] = Field(min_length=1)
    error: str | None = None

    @field_validator("error")
    @classmethod
    def _reject_layout_error(cls, value: str | None) -> str | None:
        if value is not None:
            raise ValueError(f"SeatingLayout returned error: {value}")
        return value


class SeatMapPayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    showtime_id: str
    theatre_slug: str | None = None
    theatre_name: str | None = None
    auditorium: str | None = None
    attributes: list[str] = Field(default_factory=list)
    seating_layout: SeatingLayout = Field(alias="seatingLayout")
    source: Literal["rsc", "xhr", "dom_fallback", "fixture"] = "rsc"
    captured_at: datetime | None = None

    @field_validator("showtime_id", mode="before")
    @classmethod
    def _coerce_showtime_id(cls, value: Any) -> str:
        if isinstance(value, bool) or value is None:
            raise ValueError("showtime_id is required")
        text = str(value).strip()
        if not text:
            raise ValueError("showtime_id must not be empty")
        return text

    @property
    def rows(self) -> int:
        return self.seating_layout.rows

    @property
    def columns(self) -> int:
        return self.seating_layout.columns

    @property
    def seats(self) -> list[RawSeat]:
        return self.seating_layout.seats


class SeatCell(BaseModel):
    row_idx: int = Field(ge=0)
    col_idx: int = Field(ge=0)
    row_label: str
    seat_label: str
    status: SeatStatus
    seat_type: str
    is_accessible: bool = False
    seat_tier: str = "Regular"
    score: float | None = Field(default=None, ge=0.0, le=100.0)


class SeatMatrix(BaseModel):
    showtime_id: str
    rows: int = Field(ge=0)
    cols: int = Field(ge=0)
    row_labels: list[str] = Field(default_factory=list)
    grid: list[list[SeatCell | None]] = Field(default_factory=list)
    available_count: int = Field(default=0, ge=0)
    total_reservable_count: int = Field(default=0, ge=0)
    split_level_rows: list[int] = Field(default_factory=list)
    auditorium: str | None = None


class ScoredBlock(BaseModel):
    row_idx: int = Field(ge=0)
    row_label: str
    start_col: int = Field(ge=0)
    end_col: int = Field(ge=0)
    seat_labels: list[str] = Field(min_length=1)
    seat_scores: list[float] = Field(min_length=1)
    block_score: float = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_block_bounds(self) -> ScoredBlock:
        if self.end_col < self.start_col:
            raise ValueError("end_col must be >= start_col")
        if len(self.seat_labels) != len(self.seat_scores):
            raise ValueError("seat_labels and seat_scores must have equal length")
        return self


class ScoredShowtime(BaseModel):
    showtime: ShowtimeCandidate
    best_block: ScoredBlock
    block_score: float = Field(ge=0.0, le=100.0)
    format_bonus: float = Field(ge=0.0, le=100.0)
    scarcity_score: float = Field(ge=0.0, le=100.0)
    composite_score: float = Field(ge=0.0, le=100.0)
    available_count: int = Field(ge=0)
    total_reservable_count: int = Field(ge=0)
    matrix: SeatMatrix
    booking_url: str = ""

    @model_validator(mode="after")
    def _populate_booking_url(self) -> ScoredShowtime:
        if not self.booking_url.strip():
            self.booking_url = (
                self.showtime.booking_url
                or f"https://www.amctheatres.com/showtimes/{self.showtime.showtime_id}/seats"
            )
        return self


class EmptyResultDiagnostic(BaseModel):
    eliminated_at_stage: str
    stage1_theaters_remaining: int = Field(default=0, ge=0)
    stage2_showtimes_found: int = Field(default=0, ge=0)
    stage2_after_filters: int = Field(default=0, ge=0)
    stage3_fetches_attempted: int = Field(default=0, ge=0)
    stage3_threshold_filtered: int = Field(default=0, ge=0)
    highest_near_miss_score: float | None = None
    highest_near_miss: ScoredShowtime | None = None
    reason: str
    suggestion: str


class QuerySnapshot(BaseModel):
    query_hash: str
    query: ShowtimeQuery
    all_scored: list[ScoredShowtime] = Field(default_factory=list)
    funnel_stats: dict[str, int] = Field(default_factory=dict)
    created_at: float
    expires_at: float


class SearchProgressEvent(BaseModel):
    stage: Literal["stage1", "stage2", "stage3", "complete"] = "stage3"
    checked_count: int = Field(default=0, ge=0)
    total_to_check: int = Field(default=0, ge=0)
    matches_found: int = Field(default=0, ge=0)
    latest_match: ScoredShowtime | None = None
    message: str = ""
    is_final: bool = False
    results: list[ScoredShowtime] = Field(default_factory=list)
    diagnostic: EmptyResultDiagnostic | None = None
    query_hash: str | None = None
    snapshot: QuerySnapshot | None = None
