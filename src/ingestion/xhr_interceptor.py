from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from src.discovery.movie_resolver import (
    _RSC_REF_RE,
    extract_next_f_chunks,
    parse_rsc_flight_stream,
    resolve_rsc_refs,
)
from src.discovery.showtime_fetcher import (
    BrowserPoolProtocol,
    RateGovernorProtocol,
    _dedupe_str_ci,
    _extract_raw_attributes,
    _format_auditorium,
    detect_waf_block,
)
from src.ingestion.browser_pool import is_driver_disconnect_error
from src.ingestion.rate_governor import WAFChallengeError
from src.ingestion.schema_guard import DEFAULT_DEAD_LETTER_DIR, SchemaDriftError, SchemaGuard
from src.models.schemas import SeatMapPayload

_STATIC_ASSET_EXTS = (
    ".js",
    ".css",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".woff",
    ".woff2",
    ".ico",
    ".map",
    ".ttf",
    ".otf",
)
_IGNORED_AMC_SUBDOMAINS = frozenset(
    {
        "gtm.amctheatres.com",
        "analytics.amctheatres.com",
        "metrics.amctheatres.com",
    }
)
_GRID_REPEAT_RE = re.compile(r"repeat\(\s*(\d+)\s*,", re.IGNORECASE)
_SEAT_LABEL_NAME_RE = re.compile(r"\bseat\s+([A-Za-z0-9-]+)\b", re.IGNORECASE)


class SeatMapExtractionError(SchemaDriftError):
    """Raised when a 200 OK AMC seat page contains neither WAF signals nor seat-map data."""


@dataclass(slots=True)
class SeatFetchRequest:
    showtime_id: str
    theater_slug: str = "unknown"
    url: str | None = None
    theatre_name: str | None = None
    auditorium: str | None = None
    attributes: tuple[str, ...] | list[str] = ()


@dataclass(slots=True)
class SeatMapResult:
    showtime_id: str
    theater_slug: str = "unknown"
    payload: SeatMapPayload | None = None
    source: Literal["rsc", "xhr", "dom_fallback", "fixture"] | str = "rsc"
    error: BaseException | None = None
    display: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.payload is not None and self.error is None


def build_seat_map_url(showtime_id: str) -> str:
    return f"https://www.amctheatres.com/showtimes/{showtime_id.strip()}/seats"


def _is_amc_target_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
        return False
    path_lower = parsed.path.lower()
    if path_lower.startswith("/_next/static/") or path_lower.endswith(_STATIC_ASSET_EXTS):
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return not parsed.scheme
    if host in _IGNORED_AMC_SUBDOMAINS:
        return False
    return host == "amctheatres.com" or host.endswith(".amctheatres.com")


def _clean_rsc_optional(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    if not stripped or stripped == "$undefined" or _RSC_REF_RE.match(stripped):
        return None
    return stripped


def _clean_undefined_tree(obj: Any) -> Any:
    if obj == "$undefined":
        return None
    if isinstance(obj, Mapping):
        return {str(k): _clean_undefined_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_undefined_tree(item) for item in obj]
    return obj


def _merge_attributes(st_attrs: Sequence[str], req_attrs: Sequence[str]) -> list[str]:
    cleaned_req = [a.strip() for a in req_attrs if isinstance(a, str) and a.strip()]
    return _dedupe_str_ci([*st_attrs, *cleaned_req])


def _find_showtime_with_layout(node: Any, seen: set[int] | None = None) -> dict[str, Any] | None:
    if seen is None:
        seen = set()
    oid = id(node)
    if oid in seen:
        return None
    seen.add(oid)

    if isinstance(node, Mapping):
        if "showtime" in node and isinstance(node["showtime"], Mapping):
            st = node["showtime"]
            sl_key = (
                "seatingLayout"
                if "seatingLayout" in st
                else ("seating_layout" if "seating_layout" in st else None)
            )
            if sl_key is not None and st.get(sl_key) not in (None, "$undefined"):
                return dict(st)

        sl_key = (
            "seatingLayout"
            if "seatingLayout" in node
            else ("seating_layout" if "seating_layout" in node else None)
        )
        if sl_key is not None and node.get(sl_key) not in (None, "$undefined"):
            return dict(node)

        for value in node.values():
            found = _find_showtime_with_layout(value, seen)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_showtime_with_layout(item, seen)
            if found is not None:
                return found
    return None


def _build_envelope_from_showtime_obj(
    st_obj: Mapping[str, Any],
    request: SeatFetchRequest,
    *,
    source: Literal["rsc", "xhr"],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    raw_layout = (
        st_obj["seatingLayout"]
        if "seatingLayout" in st_obj
        else st_obj.get("seating_layout")
    )
    if isinstance(raw_layout, Mapping):
        layout: Any = dict(raw_layout)
        if layout.get("error") == "$undefined":
            layout["error"] = None
    else:
        layout = raw_layout

    theatre = st_obj.get("theatre") if isinstance(st_obj.get("theatre"), Mapping) else {}
    theatre_slug = (
        request.theater_slug
        if request.theater_slug and request.theater_slug != "unknown"
        else (_clean_rsc_optional(theatre.get("slug")) or _clean_rsc_optional(st_obj.get("theatre_slug")) or request.theater_slug)
    )
    theatre_name = (
        _clean_rsc_optional(theatre.get("name"))
        or _clean_rsc_optional(st_obj.get("theatre_name"))
        or request.theatre_name
    )

    raw_aud = st_obj.get("auditorium")
    auditorium = None if raw_aud == "$undefined" else _format_auditorium(raw_aud)
    if auditorium is None:
        auditorium = request.auditorium

    # Extract ONLY showtime.attributes & showtime.showtimeHeaderInfoAttributes (never movie.runTimeAttributes)
    st_attrs = _extract_raw_attributes(st_obj)
    attributes = _merge_attributes(st_attrs, request.attributes)

    sid = request.showtime_id.strip() or str(st_obj.get("showtimeId") or st_obj.get("showtime_id") or "").strip()

    envelope: dict[str, Any] = {
        "showtime_id": sid,
        "theatre_slug": theatre_slug,
        "theatre_name": theatre_name,
        "auditorium": auditorium,
        "attributes": attributes,
        "seatingLayout": layout,
        "source": source,
        "captured_at": datetime.now(timezone.utc),
    }

    raw_display = st_obj.get("display")
    display = _clean_undefined_tree(raw_display) if isinstance(raw_display, Mapping) else None
    return envelope, display


def extract_seat_map_from_rsc_payload(
    text: str,
    request: SeatFetchRequest,
    *,
    is_flight_stream: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """Extract seat-map envelope and display metadata from Next.js RSC HTML or ?_rsc= stream."""
    if not text or not text.strip():
        return None

    if is_flight_stream:
        chunk_map, roots = parse_rsc_flight_stream([text])
    else:
        chunks = extract_next_f_chunks(text)
        chunk_map, roots = parse_rsc_flight_stream(chunks)
        if not roots and not text.lstrip().startswith("<"):
            chunk_map, roots = parse_rsc_flight_stream([text])

    if not roots:
        return None

    resolved = [resolve_rsc_refs(root, chunk_map) for root in roots] if chunk_map else roots
    for root in resolved:
        st_obj = _find_showtime_with_layout(root)
        if st_obj is not None:
            return _build_envelope_from_showtime_obj(st_obj, request, source="rsc")
    return None


def _extract_seat_map_from_json_obj(
    data: Any,
    request: SeatFetchRequest,
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    if not isinstance(data, Mapping):
        return None

    if "showtime" in data and isinstance(data["showtime"], Mapping):
        st = data["showtime"]
        if "seatingLayout" in st or "seating_layout" in st:
            return _build_envelope_from_showtime_obj(st, request, source="xhr")

    if "seatingLayout" in data or "seating_layout" in data:
        return _build_envelope_from_showtime_obj(data, request, source="xhr")

    if {"rows", "columns", "seats"} <= set(data.keys()):
        wrapped = {"seatingLayout": dict(data)}
        return _build_envelope_from_showtime_obj(wrapped, request, source="xhr")

    return None


class _SeatGridHTMLParser(HTMLParser):
    """Stdlib HTML parser for div[role='grid'][aria-label='Seat Selection Map'] DOM fallback."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.declared_cols: int | None = None
        self.rows: list[list[dict[str, Any]]] = []

        self._in_grid = False
        self._grid_depth = 0

        self._in_row = False
        self._row_depth = 0
        self._current_row: list[dict[str, Any]] = []

        self._in_direct_spacer = False
        self._spacer_depth = 0

        self._in_cell = False
        self._cell_depth = 0
        self._label_class = ""
        self._input_name = ""
        self._input_aria = ""
        self._input_disabled = False
        self._svg_fills: list[str] = []

    @staticmethod
    def _attrs_dict(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        return {k.lower(): ("" if v is None else v) for k, v in attrs}

    @staticmethod
    def _has_attr(attrs: list[tuple[str, str | None]], name: str) -> bool:
        target = name.lower()
        return any(k.lower() == target for k, _ in attrs)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = self._attrs_dict(attrs)

        if not self._in_grid:
            if (
                t == "div"
                and attr_map.get("role", "").strip().lower() == "grid"
                and "seat selection map" in attr_map.get("aria-label", "").lower()
            ):
                self._in_grid = True
                self._grid_depth = 1
                style = attr_map.get("style", "")
                m = _GRID_REPEAT_RE.search(style)
                if m:
                    self.declared_cols = int(m.group(1))
            return

        if t == "div":
            self._grid_depth += 1
            role = attr_map.get("role", "").strip().lower()
            if not self._in_row and role == "row":
                self._in_row = True
                self._row_depth = self._grid_depth
                self._current_row = []
                return

            if self._in_row and not self._in_cell and not self._in_direct_spacer:
                if role == "gridcell":
                    self._in_cell = True
                    self._cell_depth = self._grid_depth
                    self._label_class = ""
                    self._input_name = ""
                    self._input_aria = ""
                    self._input_disabled = False
                    self._svg_fills = []
                    return
                if self._grid_depth == self._row_depth + 1:
                    self._in_direct_spacer = True
                    self._spacer_depth = self._grid_depth
                    return

        if not self._in_cell:
            return

        if t == "label":
            self._label_class = f"{self._label_class} {attr_map.get('class', '')}".strip()
        elif t == "input":
            if attr_map.get("name"):
                self._input_name = attr_map["name"].strip()
            if attr_map.get("aria-label"):
                self._input_aria = attr_map["aria-label"].strip()
            if self._has_attr(attrs, "disabled"):
                self._input_disabled = True
        elif t == "path":
            fill = attr_map.get("fill", "").strip()
            if fill:
                self._svg_fills.append(fill)

    def handle_endtag(self, tag: str) -> None:
        if not self._in_grid:
            return
        t = tag.lower()
        if t != "div":
            return

        if self._in_cell and self._grid_depth == self._cell_depth:
            self._current_row.append(self._finalize_cell())
            self._in_cell = False
        elif self._in_direct_spacer and self._grid_depth == self._spacer_depth:
            self._current_row.append(
                {
                    "available": False,
                    "name": "",
                    "type": "NotASeat",
                    "seatTier": "Regular",
                    "shouldDisplay": False,
                }
            )
            self._in_direct_spacer = False
        elif self._in_row and self._grid_depth == self._row_depth:
            self._pair_row_loveseats(self._current_row)
            self.rows.append(self._current_row)
            self._in_row = False

        self._grid_depth -= 1
        if self._grid_depth <= 0:
            self._in_grid = False

    def _finalize_cell(self) -> dict[str, Any]:
        aria_lower = self._input_aria.lower()
        class_lower = self._label_class.lower()
        fills_lower = {f.lower() for f in self._svg_fills}

        name = self._input_name
        if not name and self._input_aria:
            m = _SEAT_LABEL_NAME_RE.search(self._input_aria)
            if m:
                name = m.group(1)

        unavailable = (
            self._input_disabled
            or "occupied" in aria_lower
            or "unavailable" in aria_lower
            or "sold" in aria_lower
            or "cursor-not-allowed" in class_lower
            or "#4d4337" in fills_lower
        )
        available = not unavailable

        if "companion" in aria_lower:
            seat_type = "Companion"
        elif "wheelchair" in aria_lower or "accessible" in aria_lower:
            seat_type = "Wheelchair"
        elif "love seat" in aria_lower or "loveseat" in aria_lower:
            if "left" in aria_lower:
                seat_type = "LoveSeatLeft"
            elif "right" in aria_lower:
                seat_type = "LoveSeatRight"
            else:
                seat_type = "__LOVESEAT__"
        else:
            seat_type = "CanReserve"

        return {
            "available": available,
            "name": name,
            "type": seat_type,
            "seatTier": "Regular",
            "shouldDisplay": True,
        }

    @staticmethod
    def _pair_row_loveseats(row_cells: list[dict[str, Any]]) -> None:
        i = 0
        n = len(row_cells)
        while i < n:
            if row_cells[i]["type"] == "__LOVESEAT__":
                if i + 1 < n and row_cells[i + 1]["type"] == "__LOVESEAT__":
                    row_cells[i]["type"] = "LoveSeatLeft"
                    row_cells[i + 1]["type"] = "LoveSeatRight"
                    i += 2
                    continue
                row_cells[i]["type"] = "CanReserve"
            i += 1


def extract_seat_map_from_dom(
    html_text: str,
    request: SeatFetchRequest,
) -> dict[str, Any] | None:
    """Fallback DOM/SVG seat-grid extractor using stdlib HTMLParser."""
    if not html_text or "seat selection map" not in html_text.lower():
        return None

    parser = _SeatGridHTMLParser()
    parser.feed(html_text)
    parser.close()

    if not parser.rows:
        return None

    total_cols = max(parser.declared_cols or 0, *(len(r) for r in parser.rows))
    if total_cols < 1:
        return None

    seats: list[dict[str, Any]] = []
    for row_idx, row_cells in enumerate(parser.rows, start=1):
        for col_idx in range(1, total_cols + 1):
            if col_idx - 1 < len(row_cells):
                cell = dict(row_cells[col_idx - 1])
            else:
                cell = {
                    "available": False,
                    "name": "",
                    "type": "NotASeat",
                    "seatTier": "Regular",
                    "shouldDisplay": False,
                }
            cell["row"] = row_idx
            cell["column"] = col_idx
            seats.append(cell)

    return {
        "showtime_id": request.showtime_id.strip(),
        "theatre_slug": request.theater_slug,
        "theatre_name": request.theatre_name,
        "auditorium": request.auditorium,
        "attributes": _merge_attributes([], request.attributes),
        "seatingLayout": {
            "rows": len(parser.rows),
            "columns": total_cols,
            "seats": seats,
            "error": None,
        },
        "source": "dom_fallback",
        "captured_at": datetime.now(timezone.utc),
    }


def _detect_seat_waf(
    body: str,
    *,
    status_code: int | None = None,
    url: str = "",
) -> str | None:
    reason = detect_waf_block(body, status_code=status_code)
    if reason:
        return reason

    lowered = body.lower()
    if "error 500" in lowered:
        return "AMC soft ERROR 500 page detected"
    if (
        "just a moment" in lowered
        or "cf_chl_opt" in lowered
        or "checking your browser" in lowered
    ):
        return "Cloudflare Turnstile or browser challenge detected"
    if "queue.amctheatres.com" in url.lower() or "queue.amctheatres.com" in lowered:
        return "Queue-it waiting room stall detected"
    return None


async def fetch_seat_map_from_page(
    page: Any,
    request: SeatFetchRequest,
    guard: SchemaGuard,
    *,
    timeout_ms: int = 30_000,
) -> SeatMapResult:
    """Navigate to /showtimes/{id}/seats, intercept RSC/XHR responses, or fall back to DOM."""
    target_url = request.url or build_seat_map_url(request.showtime_id)

    pending_tasks: set[asyncio.Task[Any]] = set()
    xhr_candidate: tuple[dict[str, Any], dict[str, Any] | None] | None = None
    rsc_candidate: tuple[dict[str, Any], dict[str, Any] | None] | None = None
    waf_signals: list[tuple[int | None, str, str]] = []

    async def _handle_response(response: Any) -> None:
        nonlocal xhr_candidate, rsc_candidate
        resp_url = str(getattr(response, "url", "") or "")
        if not _is_amc_target_url(resp_url):
            return

        status = getattr(response, "status", None)
        raw_headers = getattr(response, "headers", {}) or {}
        headers = {str(k).lower(): str(v) for k, v in raw_headers.items()} if isinstance(raw_headers, Mapping) else {}
        content_type = headers.get("content-type", "").lower()

        if content_type.startswith(("image/", "font/", "video/", "audio/")):
            return

        try:
            body_text = await asyncio.wait_for(response.text(), timeout=5.0)
        except Exception:
            if isinstance(status, int) and (status in (403, 429) or status >= 500):
                waf_signals.append((status, f"HTTP {status} from {resp_url}", ""))
            return

        if isinstance(status, int) and (status in (403, 429) or status >= 500):
            waf_signals.append((status, f"HTTP {status} from {resp_url}", body_text[:500]))
            return

        if "json" in content_type or ("/seat" in resp_url.lower() and body_text.lstrip().startswith("{")):
            try:
                parsed_json = json.loads(body_text)
            except json.JSONDecodeError:
                parsed_json = None
            if parsed_json is not None:
                extracted = _extract_seat_map_from_json_obj(parsed_json, request)
                if extracted is not None and xhr_candidate is None:
                    xhr_candidate = extracted
                    return

        if "text/x-component" in content_type or "_rsc=" in resp_url.lower():
            extracted = extract_seat_map_from_rsc_payload(
                body_text, request, is_flight_stream=True
            )
            if extracted is not None and rsc_candidate is None:
                rsc_candidate = extracted
                return

        if "html" in content_type or "__next_f" in body_text:
            extracted = extract_seat_map_from_rsc_payload(
                body_text, request, is_flight_stream=False
            )
            if extracted is not None and rsc_candidate is None:
                rsc_candidate = extracted
                return

        if waf_reason := _detect_seat_waf(body_text, status_code=status, url=resp_url):
            waf_signals.append((status, waf_reason, body_text[:500]))

    def _on_response(response: Any) -> None:
        task = asyncio.create_task(_handle_response(response))
        pending_tasks.add(task)
        task.add_done_callback(pending_tasks.discard)

    page.on("response", _on_response)
    goto_resp: Any = None
    try:
        goto_resp = await page.goto(
            target_url, wait_until="domcontentloaded", timeout=timeout_ms
        )
        if pending_tasks:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*list(pending_tasks), return_exceptions=True),
                    timeout=3.0,
                )
        page_html = await page.content()
    finally:
        with contextlib.suppress(Exception):
            page.remove_listener("response", _on_response)
        for task in list(pending_tasks):
            if not task.done():
                task.cancel()
        if pending_tasks:
            await asyncio.gather(*list(pending_tasks), return_exceptions=True)

    goto_status = getattr(goto_resp, "status", None) if goto_resp is not None else None
    current_url = str(getattr(page, "url", "") or getattr(page, "current_url", "") or target_url)

    # 1. XHR JSON takes highest precedence; malformed XHR raises SchemaDriftError (no DOM fallback)
    if xhr_candidate is not None:
        payload = guard.validate(xhr_candidate[0], request.showtime_id, source="xhr")
        return SeatMapResult(
            showtime_id=request.showtime_id,
            theater_slug=request.theater_slug,
            payload=payload,
            source="xhr",
            display=xhr_candidate[1],
        )

    # 2. RSC response or HTML __next_f payload; malformed RSC raises SchemaDriftError (no DOM fallback)
    if rsc_candidate is None and page_html:
        rsc_candidate = extract_seat_map_from_rsc_payload(
            page_html, request, is_flight_stream=False
        )
    if rsc_candidate is not None:
        payload = guard.validate(rsc_candidate[0], request.showtime_id, source="rsc")
        return SeatMapResult(
            showtime_id=request.showtime_id,
            theater_slug=request.theater_slug,
            payload=payload,
            source="rsc",
            display=rsc_candidate[1],
        )

    # 3. WAF / Queue-it / soft ERROR 500 detection when no layout was extracted
    if waf_reason := _detect_seat_waf(page_html, status_code=goto_status, url=current_url):
        raise WAFChallengeError(
            waf_reason,
            status_code=goto_status,
            theater_slug=request.theater_slug,
            showtime_id=request.showtime_id,
            body=page_html[:500],
            reason=waf_reason,
        )
    if waf_signals:
        sig_status, sig_reason, sig_body = waf_signals[0]
        raise WAFChallengeError(
            sig_reason,
            status_code=sig_status,
            theater_slug=request.theater_slug,
            showtime_id=request.showtime_id,
            body=sig_body,
            reason=sig_reason,
        )

    # 4. DOM/SVG fallback ONLY when RSC/XHR yielded no seatingLayout and no WAF error
    dom_envelope = extract_seat_map_from_dom(page_html, request)
    if dom_envelope is not None:
        payload = guard.validate(dom_envelope, request.showtime_id, source="dom_fallback")
        return SeatMapResult(
            showtime_id=request.showtime_id,
            theater_slug=request.theater_slug,
            payload=payload,
            source="dom_fallback",
            display=None,
        )

    # 5. Neither WAF nor seat grid found -> record diagnostic dead-letter and raise
    try:
        guard.validate(
            {
                "showtime_id": request.showtime_id,
                "url": current_url,
                "status": goto_status,
                "html_snippet": page_html[:1000],
            },
            request.showtime_id,
        )
    except SchemaDriftError as exc:
        raise SeatMapExtractionError(
            f"No seat-map payload or DOM grid found for showtime {request.showtime_id}",
            showtime_id=exc.showtime_id,
            dead_letter_path=exc.dead_letter_path,
            validation_errors=exc.validation_errors,
        ) from exc
    raise SeatMapExtractionError(
        f"No seat-map payload or DOM grid found for showtime {request.showtime_id}",
        showtime_id=request.showtime_id,
    )


async def stream_seat_maps(
    requests: Sequence[SeatFetchRequest | str],
    pool: BrowserPoolProtocol,
    governor: RateGovernorProtocol | None = None,
    guard: SchemaGuard | None = None,
    *,
    max_concurrency: int = 3,
    timeout_ms: int = 30_000,
    dead_letter_dir: Path | str | None = None,
) -> AsyncIterator[SeatMapResult]:
    """Stream validated seat-map results incrementally using a bounded worker pool."""
    normalized: list[SeatFetchRequest] = [
        SeatFetchRequest(showtime_id=req) if isinstance(req, str) else req
        for req in requests
    ]
    if not normalized:
        return

    active_guard = guard or SchemaGuard(dead_letter_dir=dead_letter_dir or DEFAULT_DEAD_LETTER_DIR)
    worker_count = min(max(1, min(max_concurrency, 3)), len(normalized))

    work_queue: asyncio.Queue[SeatFetchRequest] = asyncio.Queue()
    for req in normalized:
        work_queue.put_nowait(req)

    result_queue: asyncio.Queue[SeatMapResult | object] = asyncio.Queue()
    sentinel = object()
    driver_dead = False
    consecutive_driver_errors = 0
    abort_threshold = max(2, worker_count)

    async def _worker() -> None:
        nonlocal driver_dead, consecutive_driver_errors
        try:
            while not driver_dead:
                try:
                    req = work_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

                is_open_fn = getattr(governor, "is_circuit_open", None)
                if callable(is_open_fn) and is_open_fn(req.theater_slug):
                    continue

                reserve_fn = getattr(governor, "try_reserve_seat_fetch", None)
                if governor is not None and callable(reserve_fn):
                    if not reserve_fn():
                        break
                    reserved_externally = True
                else:
                    reserved_externally = False

                async def _op(target_req: SeatFetchRequest = req) -> SeatMapResult:
                    async with pool.acquire_page() as page:
                        return await fetch_seat_map_from_page(
                            page,
                            target_req,
                            active_guard,
                            timeout_ms=timeout_ms,
                        )

                try:
                    if governor is None:
                        res = await _op()
                    elif reserved_externally:
                        try:
                            res = await governor.execute(
                                req.theater_slug,
                                _op,
                                is_seat_fetch=False,
                            )
                        except TypeError:
                            res = await governor.execute(req.theater_slug, _op)
                    else:
                        res = await governor.execute(
                            req.theater_slug,
                            _op,
                            is_seat_fetch=True,
                        )
                    consecutive_driver_errors = 0
                    await result_queue.put(res)
                except Exception as exc:
                    if is_driver_disconnect_error(exc):
                        consecutive_driver_errors += 1
                        if consecutive_driver_errors >= abort_threshold:
                            driver_dead = True
                    else:
                        consecutive_driver_errors = 0
                    await result_queue.put(
                        SeatMapResult(
                            showtime_id=req.showtime_id,
                            theater_slug=req.theater_slug,
                            payload=None,
                            error=exc,
                        )
                    )
        finally:
            await result_queue.put(sentinel)

    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    active_workers = worker_count
    try:
        while active_workers > 0:
            item = await result_queue.get()
            if item is sentinel:
                active_workers -= 1
                continue
            assert isinstance(item, SeatMapResult)
            yield item
    finally:
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


async def iter_seat_map_payloads(
    requests: Sequence[SeatFetchRequest | str],
    pool: BrowserPoolProtocol,
    governor: RateGovernorProtocol | None = None,
    guard: SchemaGuard | None = None,
    *,
    max_concurrency: int = 3,
    timeout_ms: int = 30_000,
    dead_letter_dir: Path | str | None = None,
    raise_on_error: bool = False,
) -> AsyncIterator[SeatMapPayload]:
    """Convenience async iterator yielding validated SeatMapPayload objects incrementally."""
    async with contextlib.aclosing(
        stream_seat_maps(
            requests,
            pool,
            governor=governor,
            guard=guard,
            max_concurrency=max_concurrency,
            timeout_ms=timeout_ms,
            dead_letter_dir=dead_letter_dir,
        )
    ) as stream:
        async for result in stream:
            if result.error is not None:
                if raise_on_error:
                    raise result.error
                continue
            if result.payload is not None:
                yield result.payload
