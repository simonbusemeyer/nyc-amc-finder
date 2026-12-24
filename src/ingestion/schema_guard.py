from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from src.discovery.movie_resolver import _RSC_REF_RE
from src.discovery.showtime_fetcher import _extract_raw_attributes, _format_auditorium
from src.models.schemas import SeatMapPayload

DEFAULT_DEAD_LETTER_DIR = Path("data/dead_letter")

_SENSITIVE_KEY_RE = re.compile(
    r"(cookie|authorization|token|secret|password|api[_-]?key|x-amc-vendor-key|proxy)",
    re.IGNORECASE,
)
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s:]+):([^/@\s]*)@")
_QUERY_TOKEN_RE = re.compile(
    r"([?&](?:queueittoken|token|access_token|auth|api_key)=)([^&\s]+)",
    re.IGNORECASE,
)


class SchemaDriftError(RuntimeError):
    """Raised when an AMC seat-map payload fails strict schema validation."""

    def __init__(
        self,
        message: str,
        *,
        showtime_id: str,
        dead_letter_path: Path | None = None,
        validation_errors: Sequence[Mapping[str, Any] | str] | None = None,
    ) -> None:
        super().__init__(message)
        self.showtime_id = showtime_id
        self.dead_letter_path = dead_letter_path
        self.validation_errors: list[dict[str, Any]] = [
            dict(err) if isinstance(err, Mapping) else {"msg": str(err)}
            for err in (validation_errors or ())
        ]


def _sanitize_filename_component(showtime_id: Any) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(showtime_id)).strip("._")
    safe = safe.replace("..", "_")
    return safe or "unknown"


def _sanitize_string(value: str) -> str:
    cleaned = _URL_CREDS_RE.sub(r"\1[REDACTED]:[REDACTED]@", value)
    cleaned = _QUERY_TOKEN_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def sanitize_payload_for_dead_letter(obj: Any) -> Any:
    """Recursively redact secrets, cookies, tokens, and proxy credentials."""
    if isinstance(obj, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_payload_for_dead_letter(v)
        return sanitized
    if isinstance(obj, list):
        return [sanitize_payload_for_dead_letter(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_payload_for_dead_letter(item) for item in obj]
    if isinstance(obj, str):
        return _sanitize_string(obj)
    return obj


def _write_dead_letter(
    raw_payload: Any,
    showtime_id: str,
    validation_errors: Sequence[Mapping[str, Any]],
    dead_letter_dir: Path,
) -> Path:
    resolved_dir = dead_letter_dir.expanduser().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    safe_id = _sanitize_filename_component(showtime_id)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_path = (resolved_dir / f"{ts}_{safe_id}.json").resolve()
    if out_path.parent != resolved_dir:
        out_path = resolved_dir / f"{ts}_unknown.json"

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "showtime_id": str(showtime_id),
        "validation_errors": list(validation_errors),
        "payload": sanitize_payload_for_dead_letter(raw_payload),
    }
    out_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return out_path


def _clean_optional_text(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    if not stripped or stripped == "$undefined" or _RSC_REF_RE.match(stripped):
        return None
    return stripped


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_envelope(
    raw_payload: Mapping[str, Any],
    showtime_id: str,
    *,
    source: Literal["rsc", "xhr", "dom_fallback", "fixture"] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        "showtime" in raw_payload
        and isinstance(raw_payload["showtime"], Mapping)
        and "seatingLayout" not in raw_payload
        and "seating_layout" not in raw_payload
    ):
        st = raw_payload["showtime"]
        theatre = st.get("theatre") if isinstance(st.get("theatre"), Mapping) else {}
        normalized: dict[str, Any] = {}

        resolved_sid = showtime_id.strip() if isinstance(showtime_id, str) and showtime_id.strip() else st.get("showtimeId") or st.get("showtime_id")
        if resolved_sid is not None:
            normalized["showtime_id"] = resolved_sid

        t_slug = _clean_optional_text(theatre.get("slug")) or _clean_optional_text(
            st.get("theatre_slug") or raw_payload.get("theatre_slug")
        )
        t_name = _clean_optional_text(theatre.get("name")) or _clean_optional_text(
            st.get("theatre_name") or raw_payload.get("theatre_name")
        )
        auditorium = _format_auditorium(st.get("auditorium"))
        if auditorium is None:
            auditorium = _clean_optional_text(raw_payload.get("auditorium"))

        attrs = _extract_raw_attributes(st)
        if not attrs and isinstance(raw_payload.get("attributes"), list):
            attrs = [str(a).strip() for a in raw_payload["attributes"] if isinstance(a, str) and a.strip()]

        if t_slug is not None:
            normalized["theatre_slug"] = t_slug
        if t_name is not None:
            normalized["theatre_name"] = t_name
        if auditorium is not None:
            normalized["auditorium"] = auditorium
        if attrs:
            normalized["attributes"] = attrs
        if "seatingLayout" in st:
            normalized["seatingLayout"] = st["seatingLayout"]
        elif "seating_layout" in st:
            normalized["seatingLayout"] = st["seating_layout"]
        if "source" in raw_payload:
            normalized["source"] = raw_payload["source"]
        if "captured_at" in raw_payload:
            normalized["captured_at"] = raw_payload["captured_at"]
    else:
        normalized = dict(raw_payload)
        if "showtime_id" not in normalized and "showtimeId" in normalized:
            normalized["showtime_id"] = normalized["showtimeId"]
        if isinstance(showtime_id, str) and showtime_id.strip():
            normalized.setdefault("showtime_id", showtime_id.strip())
        if "seatingLayout" not in normalized and "seating_layout" in normalized:
            normalized["seatingLayout"] = normalized["seating_layout"]
        if "theatre_slug" not in normalized and "theater_slug" in normalized:
            normalized["theatre_slug"] = normalized["theater_slug"]
        if "theatre_name" not in normalized and "theater_name" in normalized:
            normalized["theatre_name"] = normalized["theater_name"]
        if isinstance(normalized.get("attributes"), Mapping):
            normalized["attributes"] = _extract_raw_attributes(normalized)

    if metadata:
        for key, value in metadata.items():
            if value is not None and (key not in normalized or normalized[key] is None):
                normalized[key] = value
    if source is not None:
        normalized["source"] = source

    return normalized


def _pre_validate_strict(normalized: Mapping[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    layout = normalized.get("seatingLayout")
    if not isinstance(layout, Mapping):
        return errors

    for dim_key in ("rows", "columns"):
        if dim_key in layout and not _is_strict_int(layout[dim_key]):
            errors.append(
                {
                    "loc": ["seatingLayout", dim_key],
                    "msg": f"{dim_key} must be an int (not bool/float/str)",
                    "type": "int_type_strict",
                }
            )

    seats = layout.get("seats")
    if isinstance(seats, list):
        for idx, seat in enumerate(seats):
            if not isinstance(seat, Mapping):
                continue
            for coord_key in ("row", "column"):
                if coord_key in seat and not _is_strict_int(seat[coord_key]):
                    errors.append(
                        {
                            "loc": ["seatingLayout", "seats", idx, coord_key],
                            "msg": f"{coord_key} must be an int (not bool/float/str)",
                            "type": "int_type_strict",
                        }
                    )
            if "available" in seat and not isinstance(seat["available"], bool):
                errors.append(
                    {
                        "loc": ["seatingLayout", "seats", idx, "available"],
                        "msg": "available must be a strict bool",
                        "type": "bool_type_strict",
                    }
                )
            tier_key = "seatTier" if "seatTier" in seat else ("seat_tier" if "seat_tier" in seat else None)
            if tier_key is not None and not isinstance(seat[tier_key], str):
                errors.append(
                    {
                        "loc": ["seatingLayout", "seats", idx, tier_key],
                        "msg": f"{tier_key} must be a string",
                        "type": "string_type_strict",
                    }
                )
            disp_key = (
                "shouldDisplay"
                if "shouldDisplay" in seat
                else ("should_display" if "should_display" in seat else None)
            )
            if disp_key is not None and not isinstance(seat[disp_key], bool):
                errors.append(
                    {
                        "loc": ["seatingLayout", "seats", idx, disp_key],
                        "msg": f"{disp_key} must be a strict bool",
                        "type": "bool_type_strict",
                    }
                )

    return errors


class SchemaGuard:
    """Strict Pydantic v2 validator for AMC seat-map payloads with dead-letter logging."""

    def __init__(self, dead_letter_dir: Path | str | None = None) -> None:
        self._dead_letter_dir = (
            DEFAULT_DEAD_LETTER_DIR
            if dead_letter_dir is None
            else Path(dead_letter_dir)
        )

    @property
    def dead_letter_dir(self) -> Path:
        return self._dead_letter_dir

    def validate(
        self,
        raw_payload: Any,
        showtime_id: str,
        *,
        source: Literal["rsc", "xhr", "dom_fallback", "fixture"] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> SeatMapPayload:
        sid = str(showtime_id)
        if isinstance(raw_payload, SeatMapPayload):
            updates: dict[str, Any] = {}
            if sid.strip() and raw_payload.showtime_id != sid.strip():
                updates["showtime_id"] = sid.strip()
            if source is not None and raw_payload.source != source:
                updates["source"] = source
            return raw_payload.model_copy(update=updates) if updates else raw_payload

        if not isinstance(raw_payload, Mapping):
            errors = [
                {
                    "loc": [],
                    "msg": f"Expected mapping payload, got {type(raw_payload).__name__}",
                    "type": "type_error.mapping",
                }
            ]
            dl_path = _write_dead_letter(raw_payload, sid, errors, self._dead_letter_dir)
            raise SchemaDriftError(
                f"Schema drift for showtime {sid}: payload is not a mapping",
                showtime_id=sid,
                dead_letter_path=dl_path,
                validation_errors=errors,
            )

        normalized = _normalize_envelope(raw_payload, sid, source=source, metadata=metadata)
        strict_errors = _pre_validate_strict(normalized)
        if strict_errors:
            dl_path = _write_dead_letter(raw_payload, sid, strict_errors, self._dead_letter_dir)
            raise SchemaDriftError(
                f"Schema drift for showtime {sid}: {strict_errors[0]['msg']}",
                showtime_id=sid,
                dead_letter_path=dl_path,
                validation_errors=strict_errors,
            )

        try:
            return SeatMapPayload.model_validate(normalized)
        except ValidationError as exc:
            err_list: list[dict[str, Any]] = []
            for err in exc.errors(include_url=False, include_input=False):
                item = dict(err)
                item["loc"] = list(item.get("loc", ()))
                err_list.append(item)
            dl_path = _write_dead_letter(raw_payload, sid, err_list, self._dead_letter_dir)
            raise SchemaDriftError(
                f"Schema drift for showtime {sid}: {exc.error_count()} validation error(s)",
                showtime_id=sid,
                dead_letter_path=dl_path,
                validation_errors=err_list,
            ) from None


def validate_seat_map(
    raw_payload: Any,
    showtime_id: str,
    dead_letter_dir: Path | str | None = DEFAULT_DEAD_LETTER_DIR,
    *,
    source: Literal["rsc", "xhr", "dom_fallback", "fixture"] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> SeatMapPayload:
    """Validate raw AMC seat-map payload or write dead-letter JSON and raise SchemaDriftError."""
    guard = SchemaGuard(dead_letter_dir=dead_letter_dir)
    return guard.validate(raw_payload, showtime_id, source=source, metadata=metadata)
