from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, AsyncContextManager, Protocol, TypeVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from zoneinfo import ZoneInfo

import httpx

from src.discovery.attribute_mapper import AttributeResult, normalize_attributes
from src.discovery.movie_resolver import (
    MovieCandidate,
    _RSC_REF_RE,
    _scan_raw_json_values,
    extract_movies_from_rsc_html,
    extract_next_f_chunks,
    matches_movie_query,
    parse_rsc_flight_stream,
    resolve_rsc_refs,
)
from src.discovery.registry import format_matches
from src.models.schemas import (
    FormatEnum,
    NYCRegistry,
    ShowtimeCandidate,
    ShowtimeQuery,
    TheaterCapability,
)

NY_TZ = ZoneInfo("America/New_York")
T = TypeVar("T")

_FORMAT_FALLBACK_BONUS: dict[str, float] = {
    "SCREENX": 55.0,
    "STANDARD": 40.0,
}

_SOLD_OUT_STATUSES = frozenset({"soldout", "sold_out", "unavailable", "notonsale"})


class ShowtimeFetchError(RuntimeError):
    """Base error for showtime provider failures."""


class WAFBlockedError(ShowtimeFetchError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        theater_slug: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.theater_slug = theater_slug


class BrowserPoolProtocol(Protocol):
    def acquire_page(self) -> AsyncContextManager[Any]: ...


class RateGovernorProtocol(Protocol):
    async def execute(
        self,
        theater_slug: str,
        op: Callable[[], Awaitable[T]],
        *,
        is_seat_fetch: bool = False,
    ) -> T: ...


class ShowtimeProvider(Protocol):
    async def fetch_theater_showtimes(
        self,
        theater: TheaterCapability,
        date_ny: date,
        movie_query: str | None = None,
    ) -> list[ShowtimeCandidate]: ...


def build_theater_showtimes_url(theater: TheaterCapability, date_ny: date) -> str:
    """Build theater showtimes URL with explicit ?date=YYYY-MM-DD (never bare /showtimes)."""
    base_url = (
        theater.showtimes_url.strip()
        if theater.showtimes_url.strip()
        else f"https://www.amctheatres.com/movie-theatres/new-york-city/{theater.slug}/showtimes"
    )
    parsed = urlparse(base_url)
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "date"]
    params.append(("date", date_ny.isoformat()))
    new_query = urlencode(params)
    return urlunparse(parsed._replace(query=new_query))


def detect_waf_block(html: str, status_code: int | None = None) -> str | None:
    """Detect HTTP 403/429/5xx or Cloudflare / AMC soft-error / Queue-it stall pages."""
    if status_code is not None:
        if status_code in (403, 429):
            return f"HTTP {status_code} rate-limited or blocked"
        if status_code >= 500:
            return f"HTTP {status_code} server error"

    lowered = html.lower()
    if "attention required! | cloudflare" in lowered or "sorry, you have been blocked" in lowered:
        return "Cloudflare block page detected"
    if "cf-error-details" in lowered:
        return "Cloudflare error details detected"
    if "error 500" in lowered and "outtakes" in lowered and "__next_f" not in html:
        return "AMC soft ERROR 500 outtakes page detected"
    if "queue.amctheatres.com" in lowered and "__next_f" not in html:
        return "Queue-it waiting room stall detected without Next.js payload"
    return None


def _dedupe_str_ci(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _clean_rsc_str(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    if not stripped or _RSC_REF_RE.match(stripped):
        return None
    return stripped


def _format_auditorium(aud_raw: Any) -> str | None:
    if isinstance(aud_raw, bool) or aud_raw is None:
        return None
    if isinstance(aud_raw, int):
        return f"Auditorium {aud_raw}"
    if isinstance(aud_raw, str):
        stripped = _clean_rsc_str(aud_raw)
        if stripped is None:
            return None
        if stripped.isascii() and stripped.isdigit():
            return f"Auditorium {int(stripped)}"
        return stripped
    return None


def _parse_bool_flag(raw: Any) -> bool:
    if raw is True:
        return True
    if isinstance(raw, str):
        return raw.strip().lower() == "true"
    return False


def _extract_attr_items(
    container: Any,
    chunk_map: Mapping[str, Any] | None = None,
    _seen: frozenset[str] = frozenset(),
) -> list[str]:
    if isinstance(container, str):
        stripped = container.strip()
        m = _RSC_REF_RE.match(stripped)
        if m:
            ref_id = m.group(1)
            if chunk_map and ref_id in chunk_map and ref_id not in _seen:
                return _extract_attr_items(chunk_map[ref_id], chunk_map, _seen | {ref_id})
            return []
        return [stripped] if stripped else []

    extracted: list[str] = []
    if isinstance(container, Mapping):
        edges = container.get("edges")
        if isinstance(edges, list):
            for edge in edges:
                if isinstance(edge, str):
                    extracted.extend(_extract_attr_items(edge, chunk_map, _seen))
                elif isinstance(edge, Mapping):
                    node = edge.get("node")
                    if isinstance(node, Mapping):
                        val = node.get("code") or node.get("name")
                        if isinstance(val, str) and val.strip() and not _RSC_REF_RE.match(val.strip()):
                            extracted.append(val.strip())
                    else:
                        val = edge.get("code") or edge.get("name")
                        if isinstance(val, str) and val.strip() and not _RSC_REF_RE.match(val.strip()):
                            extracted.append(val.strip())
    elif isinstance(container, list):
        for item in container:
            if isinstance(item, str):
                extracted.extend(_extract_attr_items(item, chunk_map, _seen))
            elif isinstance(item, Mapping):
                node = item.get("node") if isinstance(item.get("node"), Mapping) else item
                val = node.get("code") or node.get("name")
                if isinstance(val, str) and val.strip() and not _RSC_REF_RE.match(val.strip()):
                    extracted.append(val.strip())
    return extracted


def _extract_raw_attributes(
    node: Mapping[str, Any],
    chunk_map: Mapping[str, Any] | None = None,
) -> list[str]:
    raw: list[str] = []
    for key in ("attributes", "showtimeHeaderInfoAttributes"):
        if key in node:
            raw.extend(_extract_attr_items(node.get(key), chunk_map=chunk_map))
    for key in ("premiumOffering", "formatName", "seatingType"):
        val = node.get(key)
        if isinstance(val, str) and val.strip() and not _RSC_REF_RE.match(val.strip()):
            raw.append(val.strip())
    return _dedupe_str_ci(raw)


def _is_theatre_node(node: Mapping[str, Any]) -> bool:
    return any(
        k in node for k in ("theatreId", "postalCode", "stateCode", "marketName", "showtimes_url")
    )


def _parse_utc_timestamp(raw_dt: Any) -> datetime:
    text = str(raw_dt).strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _collect_text_leaves(node: Any, out: list[str]) -> None:
    if isinstance(node, str):
        cleaned = _clean_rsc_str(node)
        if cleaned is not None and cleaned != "$":
            out.append(cleaned)
        return
    if isinstance(node, list):
        if len(node) >= 4 and node[0] == "$" and isinstance(node[3], Mapping):
            _collect_text_leaves(node[3], out)
            return
        for item in node:
            _collect_text_leaves(item, out)
        return
    if isinstance(node, Mapping):
        if "children" in node:
            _collect_text_leaves(node["children"], out)


def _index_rsc_attribute_lists(roots: Sequence[Any]) -> dict[str, list[str]]:
    """Index `<ul id='...-attributes'>` text items from resolved RSC trees."""
    indexed: dict[str, list[str]] = {}
    seen_ids: set[int] = set()

    def _scan(node: Any) -> None:
        oid = id(node)
        if oid in seen_ids:
            return
        if isinstance(node, (dict, list)):
            seen_ids.add(oid)
        if isinstance(node, Mapping):
            elem_id = _clean_rsc_str(node.get("id"))
            if elem_id is not None and elem_id.endswith("-attributes") and "children" in node:
                leaves: list[str] = []
                _collect_text_leaves(node["children"], leaves)
                if leaves:
                    indexed[elem_id] = _dedupe_str_ci(leaves)
            for val in node.values():
                _scan(val)
        elif isinstance(node, list):
            for item in node:
                _scan(item)

    for root in roots:
        _scan(root)
    return indexed


def parse_showtimes_from_rsc_html(
    html: str,
    theater: TheaterCapability,
    *,
    dead_letter_path: Path | None = None,
    normalize_attrs_fn: Callable[..., AttributeResult] | None = None,
) -> list[ShowtimeCandidate]:
    """Parse AMC showtime candidates from Next.js self.__next_f.push RSC HTML or raw JSON."""
    if reason := detect_waf_block(html):
        raise WAFBlockedError(reason, theater_slug=theater.slug)

    chunks = extract_next_f_chunks(html)
    chunk_map, roots = parse_rsc_flight_stream(chunks)
    if chunk_map:
        roots = [resolve_rsc_refs(root, chunk_map) for root in roots]
    if not roots and html.lstrip().startswith(("{", "[")):
        roots = _scan_raw_json_values(html)

    movies_catalog = extract_movies_from_rsc_html(html)
    movies_by_id: dict[int, MovieCandidate] = {
        m.movie_id: m for m in movies_catalog if m.movie_id is not None
    }
    movies_by_slug: dict[str, MovieCandidate] = {m.slug.lower(): m for m in movies_catalog}
    attrs_by_element_id = _index_rsc_attribute_lists(roots)

    attr_normalizer = normalize_attrs_fn or normalize_attributes
    by_showtime_id: dict[str, ShowtimeCandidate] = {}
    explicit_slug_by_id: dict[str, bool] = {}

    def _call_normalizer(raw_attrs: list[str], context: str) -> AttributeResult:
        if dead_letter_path is not None:
            return attr_normalizer(raw_attrs, context=context, dead_letter_path=dead_letter_path)
        return attr_normalizer(raw_attrs, context=context)

    def _resolve_slug_context(
        candidate_slug: str,
        cur_title: str,
        cur_slug: str,
        cur_id: int | None,
    ) -> tuple[str, str, int | None]:
        key = candidate_slug.strip().lower()
        if not key:
            return cur_title, cur_slug, cur_id
        if key in movies_by_slug:
            indexed = movies_by_slug[key]
            return indexed.name, indexed.slug, indexed.movie_id
        if re.search(r"-\d{4,}$", key) and not cur_slug:
            derived_title = re.sub(r"-\d{4,}$", "", key).replace("-", " ").title()
            return (cur_title or derived_title), candidate_slug.strip(), _safe_int(key.rsplit("-", 1)[-1])
        return cur_title, cur_slug, cur_id

    def _walk(
        node: Any,
        movie_title: str,
        movie_slug: str,
        movie_id: int | None,
        inherited_attrs: list[str],
        inherited_auditorium: str | None,
        seen_refs: frozenset[str] = frozenset(),
    ) -> None:
        if isinstance(node, str):
            m = _RSC_REF_RE.match(node)
            if m and m.group(1) in chunk_map and m.group(1) not in seen_refs:
                ref_id = m.group(1)
                _walk(
                    chunk_map[ref_id],
                    movie_title,
                    movie_slug,
                    movie_id,
                    inherited_attrs,
                    inherited_auditorium,
                    seen_refs | {ref_id},
                )
            return

        if isinstance(node, list):
            cur_title = movie_title
            cur_slug = movie_slug
            cur_id = movie_id
            cur_attrs = inherited_attrs
            # Live Next.js App Router React <li> nodes carry `<movie-slug>-<theater-slug>-<attr1>-<attr2>...` keys
            if (
                len(node) >= 3
                and node[0] == "$"
                and node[1] == "li"
                and isinstance(node[2], str)
                and f"-{theater.slug}-" in node[2]
            ):
                slug_part, attr_part = node[2].split(f"-{theater.slug}-", 1)
                cur_title, cur_slug, cur_id = _resolve_slug_context(
                    slug_part, cur_title, cur_slug, cur_id
                )
                extra_codes = [c for c in attr_part.split("-") if c and not c.isdigit()]
                if extra_codes:
                    cur_attrs = _dedupe_str_ci([*cur_attrs, *extra_codes])

            for item in node:
                _walk(
                    item,
                    cur_title,
                    cur_slug,
                    cur_id,
                    cur_attrs,
                    inherited_auditorium,
                    seen_refs,
                )
            return

        if not isinstance(node, dict):
            return

        cur_movie_title = movie_title
        cur_movie_slug = movie_slug
        cur_movie_id = movie_id
        cur_auditorium = inherited_auditorium

        formatted_aud = _format_auditorium(node.get("auditorium"))
        if formatted_aud is None:
            formatted_aud = _format_auditorium(node.get("auditoriumName"))
        if formatted_aud is not None:
            cur_auditorium = formatted_aud

        node_attrs = _extract_raw_attributes(node, chunk_map=chunk_map)

        aria_label = _clean_rsc_str(node.get("aria-label"))
        if aria_label is not None:
            if (
                aria_label.endswith(" Showtimes")
                and not aria_label.startswith("Showtimes ")
            ):
                fmt_label = aria_label[: -len(" Showtimes")].strip()
                if fmt_label:
                    node_attrs.append(fmt_label)
            else:
                m_grp = re.match(
                    r"^.+?,\s*(.+?)\s+Showtimes by Features",
                    aria_label,
                    re.IGNORECASE,
                )
                if m_grp and not cur_movie_title:
                    cur_movie_title = m_grp.group(1).strip()

        aria_desc = _clean_rsc_str(node.get("aria-describedby"))
        if aria_desc is not None:
            desc_tokens = aria_desc.split()
            if desc_tokens:
                cur_movie_title, cur_movie_slug, cur_movie_id = _resolve_slug_context(
                    desc_tokens[0], cur_movie_title, cur_movie_slug, cur_movie_id
                )
            theater_marker = f"-{theater.slug}-"
            for tok in desc_tokens:
                if tok.endswith("-attributes") and tok in attrs_by_element_id:
                    node_attrs.extend(attrs_by_element_id[tok])
                elif theater_marker in tok and not tok.endswith("-attributes"):
                    suffix = tok.split(theater_marker, 1)[1]
                    suffix = re.sub(r"-\d+$", "", suffix)
                    if suffix and not suffix.isdigit():
                        node_attrs.append(suffix)

        cur_attrs = _dedupe_str_ci([*inherited_attrs, *node_attrs])

        # Check if this node introduces a movie context
        slug_val = _clean_rsc_str(node.get("slug"))
        name_val = _clean_rsc_str(node.get("name")) or _clean_rsc_str(node.get("title"))
        if (
            slug_val is not None
            and name_val is not None
            and not _is_theatre_node(node)
            and "showtimeId" not in node
            and "code" not in node
        ):
            looks_like_movie = (
                "movieId" in node
                or bool(re.search(r"-\d{4,}$", slug_val))
                or "runTime" in node
                or "mpaaRating" in node
                or not cur_movie_title
            )
            if looks_like_movie:
                cur_movie_slug = slug_val
                cur_movie_title = name_val
                parsed_ctx_mid = _safe_int(node.get("movieId"))
                if parsed_ctx_mid is not None:
                    cur_movie_id = parsed_ctx_mid
                elif cur_movie_slug.lower() in movies_by_slug:
                    cur_movie_id = movies_by_slug[cur_movie_slug.lower()].movie_id

        if "showtimeId" in node and "showDateTimeUtc" in node:
            sid_raw = node.get("showtimeId")
            dt_raw = node.get("showDateTimeUtc")
            if (
                sid_raw is None
                or isinstance(sid_raw, (bool, dict, list))
                or not isinstance(dt_raw, str)
            ):
                return
            sid = str(sid_raw).strip()
            if not sid or _RSC_REF_RE.match(sid):
                return
            dt_clean = _clean_rsc_str(dt_raw)
            if dt_clean is None:
                return
            try:
                starts_utc = _parse_utc_timestamp(dt_clean)
            except ValueError:
                return
            starts_nyc = starts_utc.astimezone(NY_TZ)

            # Resolve movie info with fallback chain
            st_movie_title = cur_movie_title
            st_movie_slug = cur_movie_slug
            st_movie_id = cur_movie_id
            node_override_movie_id = False

            movie_obj = node.get("movie")
            if isinstance(movie_obj, str):
                ref_match = _RSC_REF_RE.match(movie_obj.strip())
                if ref_match:
                    ref_id = ref_match.group(1)
                    if ref_id in chunk_map and ref_id not in seen_refs:
                        movie_obj = resolve_rsc_refs(
                            chunk_map[ref_id], chunk_map, seen_refs | {ref_id}
                        )
            if isinstance(movie_obj, Mapping):
                clean_movie_title = _clean_rsc_str(movie_obj.get("name")) or _clean_rsc_str(
                    movie_obj.get("title")
                )
                if clean_movie_title is not None:
                    st_movie_title = clean_movie_title
                clean_movie_slug = _clean_rsc_str(movie_obj.get("slug"))
                if clean_movie_slug is not None:
                    st_movie_slug = clean_movie_slug
                parsed_nested_mid = _safe_int(movie_obj.get("movieId"))
                if parsed_nested_mid is not None:
                    st_movie_id = parsed_nested_mid

            clean_node_name = _clean_rsc_str(node.get("movieName"))
            if clean_node_name is not None:
                st_movie_title = clean_node_name
            clean_node_slug = _clean_rsc_str(node.get("movieSlug"))
            if clean_node_slug is not None:
                st_movie_slug = clean_node_slug
            parsed_mid = _safe_int(node.get("movieId"))
            if parsed_mid is not None:
                if parsed_mid != cur_movie_id:
                    node_override_movie_id = True
                st_movie_id = parsed_mid

            if st_movie_id is not None and st_movie_id in movies_by_id:
                indexed = movies_by_id[st_movie_id]
                if not st_movie_title or node_override_movie_id:
                    st_movie_title = indexed.name
                if not st_movie_slug or node_override_movie_id:
                    st_movie_slug = indexed.slug
            elif st_movie_slug and st_movie_slug.lower() in movies_by_slug:
                indexed = movies_by_slug[st_movie_slug.lower()]
                if not st_movie_title:
                    st_movie_title = indexed.name
                if st_movie_id is None:
                    st_movie_id = indexed.movie_id

            has_explicit_slug = bool(st_movie_slug and st_movie_slug.strip())
            if not st_movie_title:
                st_movie_title = "Unknown Movie"
            if not st_movie_slug:
                st_movie_slug = re.sub(r"[^a-z0-9]+", "-", st_movie_title.lower()).strip("-")

            attr_res = _call_normalizer(cur_attrs, context=f"{theater.slug}:{sid}")
            formats = list(attr_res.formats) if attr_res.formats else [FormatEnum.STANDARD]
            seating = list(attr_res.seating)
            amenities = list(attr_res.amenities)

            status_raw = node.get("status")
            if isinstance(status_raw, str):
                status_str = _clean_rsc_str(status_raw)
            elif status_raw is not None and not isinstance(status_raw, bool):
                status_str = str(status_raw).strip() or None
            else:
                status_str = None
            is_sold_out = _parse_bool_flag(node.get("isSoldOut")) or (
                status_str.lower() in _SOLD_OUT_STATUSES if status_str is not None else False
            )
            discount_msg = _clean_rsc_str(node.get("discountMatineeMessage"))

            try:
                candidate = ShowtimeCandidate(
                    showtime_id=sid,
                    movie_title=st_movie_title,
                    movie_slug=st_movie_slug,
                    movie_id=st_movie_id,
                    theater_slug=theater.slug,
                    theater_name=theater.name,
                    borough=theater.borough,
                    starts_at_utc=starts_utc,
                    starts_at_nyc=starts_nyc,
                    formats=formats,
                    seating=seating,
                    amenities=amenities,
                    raw_attributes=cur_attrs,
                    auditorium=cur_auditorium,
                    status=status_str,
                    is_sold_out=is_sold_out,
                    discount_matinee_message=discount_msg,
                    booking_url=f"https://www.amctheatres.com/showtimes/{sid}/seats",
                )
            except ValueError:
                return

            existing = by_showtime_id.get(sid)
            if existing is None:
                by_showtime_id[sid] = candidate
                explicit_slug_by_id[sid] = has_explicit_slug
            else:
                merged_formats = list(dict.fromkeys([*existing.formats, *candidate.formats]))
                if len(merged_formats) > 1 and FormatEnum.STANDARD in merged_formats:
                    merged_formats = [f for f in merged_formats if f != FormatEnum.STANDARD]

                merged_movie_title = (
                    candidate.movie_title
                    if existing.movie_title == "Unknown Movie"
                    else existing.movie_title
                )
                merged_movie_slug = existing.movie_slug
                if (
                    existing.movie_slug == "unknown-movie"
                    and candidate.movie_slug != "unknown-movie"
                ):
                    merged_movie_slug = candidate.movie_slug
                    explicit_slug_by_id[sid] = has_explicit_slug
                elif not explicit_slug_by_id.get(sid, False) and has_explicit_slug:
                    merged_movie_slug = candidate.movie_slug
                    explicit_slug_by_id[sid] = True
                elif (
                    not re.search(r"-\d{4,}$", existing.movie_slug)
                    and re.search(r"-\d{4,}$", candidate.movie_slug)
                ):
                    merged_movie_slug = candidate.movie_slug
                    explicit_slug_by_id[sid] = True

                merged_sold_out = existing.is_sold_out or candidate.is_sold_out
                if merged_sold_out:
                    if candidate.is_sold_out and not existing.is_sold_out:
                        merged_status = candidate.status
                    elif existing.is_sold_out and not candidate.is_sold_out:
                        merged_status = existing.status
                    elif existing.status and existing.status.lower() in _SOLD_OUT_STATUSES:
                        merged_status = existing.status
                    elif candidate.status and candidate.status.lower() in _SOLD_OUT_STATUSES:
                        merged_status = candidate.status
                    else:
                        merged_status = existing.status or candidate.status
                else:
                    merged_status = existing.status or candidate.status

                by_showtime_id[sid] = existing.model_copy(
                    update={
                        "movie_title": merged_movie_title,
                        "movie_slug": merged_movie_slug,
                        "movie_id": existing.movie_id or candidate.movie_id,
                        "formats": merged_formats,
                        "seating": list(dict.fromkeys([*existing.seating, *candidate.seating])),
                        "amenities": list(
                            dict.fromkeys([*existing.amenities, *candidate.amenities])
                        ),
                        "raw_attributes": _dedupe_str_ci(
                            [*existing.raw_attributes, *candidate.raw_attributes]
                        ),
                        "auditorium": existing.auditorium or candidate.auditorium,
                        "is_sold_out": merged_sold_out,
                        "status": merged_status,
                        "discount_matinee_message": (
                            existing.discount_matinee_message
                            or candidate.discount_matinee_message
                        ),
                    }
                )
            return

        for value in node.values():
            _walk(
                value,
                cur_movie_title,
                cur_movie_slug,
                cur_movie_id,
                cur_attrs,
                cur_auditorium,
                seen_refs,
            )

    for root in roots:
        _walk(root, "", "", None, [], None)

    return list(by_showtime_id.values())


class PlaywrightShowtimeProvider:
    """Primary showtime provider extracting Next.js RSC data via Playwright or injected fetcher."""

    def __init__(
        self,
        browser_pool: BrowserPoolProtocol | None = None,
        rate_governor: RateGovernorProtocol | None = None,
        *,
        html_fetcher: Callable[[str], Awaitable[str]] | None = None,
        dead_letter_path: Path | None = None,
        normalize_attrs_fn: Callable[..., AttributeResult] | None = None,
        headless: bool = True,
        timeout_ms: int = 30_000,
    ) -> None:
        self._browser_pool = browser_pool
        self._rate_governor = rate_governor
        self._html_fetcher = html_fetcher
        self._dead_letter_path = dead_letter_path
        self._normalize_attrs_fn = normalize_attrs_fn
        self._headless = headless
        self._timeout_ms = timeout_ms

    async def _fetch_via_browser_pool(self, url: str, theater_slug: str) -> str:
        assert self._browser_pool is not None
        async with self._browser_pool.acquire_page() as page:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=self._timeout_ms)
            status = resp.status if resp is not None else None
            html = await page.content()
            if reason := detect_waf_block(html, status_code=status):
                raise WAFBlockedError(reason, status_code=status, theater_slug=theater_slug)
            return html

    async def _fetch_standalone(self, url: str, theater_slug: str) -> str:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                channel="chrome",
                headless=self._headless,
                args=["--headless=new", "--disable-blink-features=AutomationControlled"],
            )
            try:
                major = (browser.version or "131").split(".", 1)[0]
                ua = (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    f"AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36"
                )
                context = await browser.new_context(user_agent=ua)
                await context.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
                )
                page = await context.new_page()
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=self._timeout_ms)
                status = resp.status if resp is not None else None
                html = await page.content()
                if reason := detect_waf_block(html, status_code=status):
                    raise WAFBlockedError(reason, status_code=status, theater_slug=theater_slug)
                return html
            finally:
                await browser.close()

    async def fetch_theater_showtimes(
        self,
        theater: TheaterCapability,
        date_ny: date,
        movie_query: str | None = None,
    ) -> list[ShowtimeCandidate]:
        url = build_theater_showtimes_url(theater, date_ny)

        async def _do_fetch() -> str:
            if self._html_fetcher is not None:
                return await self._html_fetcher(url)
            if self._browser_pool is not None:
                return await self._fetch_via_browser_pool(url, theater.slug)
            return await self._fetch_standalone(url, theater.slug)

        if self._rate_governor is not None:
            html = await self._rate_governor.execute(
                theater.slug,
                _do_fetch,
                is_seat_fetch=False,
            )
        else:
            html = await _do_fetch()

        candidates = parse_showtimes_from_rsc_html(
            html,
            theater,
            dead_letter_path=self._dead_letter_path,
            normalize_attrs_fn=self._normalize_attrs_fn,
        )
        if movie_query and movie_query.strip():
            candidates = [
                c
                for c in candidates
                if matches_movie_query(movie_query, c.movie_title, c.movie_slug)
            ]
        return candidates


class OfficialAmcApiProvider:
    """Optional Official AMC Catalog API fallback provider when AMC_API_KEY is present."""

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        base_url: str = "https://api.amctheatres.com/v2",
        dead_letter_path: Path | None = None,
        normalize_attrs_fn: Callable[..., AttributeResult] | None = None,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("api_key must not be empty")
        self._api_key = cleaned_key
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._dead_letter_path = dead_letter_path
        self._normalize_attrs_fn = normalize_attrs_fn

    async def _resolve_theater_id(
        self,
        client: httpx.AsyncClient,
        theater: TheaterCapability,
        headers: Mapping[str, str],
    ) -> int:
        if theater.theater_id is not None:
            return theater.theater_id
        resp = await client.get(
            f"{self._base_url}/theatres",
            params={"name": theater.name},
            headers=headers,
        )
        if resp.status_code in (403, 429) or resp.status_code >= 500:
            raise WAFBlockedError(
                f"AMC API HTTP {resp.status_code}",
                status_code=resp.status_code,
                theater_slug=theater.slug,
            )
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("_embedded", {}).get("theatres", []):
            if not isinstance(item, Mapping):
                continue
            item_slug = str(item.get("slug") or "").strip().lower()
            item_name = str(item.get("name") or "").strip().lower()
            if item_slug == theater.slug.lower() or item_name == theater.name.lower():
                resolved_id = _safe_int(item.get("id"))
                if resolved_id is not None:
                    return resolved_id
        raise ShowtimeFetchError(
            f"Could not resolve numeric AMC theater_id for {theater.slug}"
        )

    async def fetch_theater_showtimes(
        self,
        theater: TheaterCapability,
        date_ny: date,
        movie_query: str | None = None,
    ) -> list[ShowtimeCandidate]:
        headers = {"X-AMC-Vendor-Key": self._api_key, "Accept": "application/json"}
        close_client = False
        client = self._client
        if client is None:
            client = httpx.AsyncClient(timeout=20.0)
            close_client = True

        try:
            theater_id = await self._resolve_theater_id(client, theater, headers)
            resp = await client.get(
                f"{self._base_url}/theatres/{theater_id}/showtimes/{date_ny:%m-%d-%Y}",
                headers=headers,
            )
            if resp.status_code in (403, 429) or resp.status_code >= 500:
                raise WAFBlockedError(
                    f"AMC API HTTP {resp.status_code}",
                    status_code=resp.status_code,
                    theater_slug=theater.slug,
                )
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if close_client:
                await client.aclose()

        attr_normalizer = self._normalize_attrs_fn or normalize_attributes
        raw_showtimes = payload.get("_embedded", {}).get("showtimes", [])
        candidates: list[ShowtimeCandidate] = []

        for item in raw_showtimes:
            if not isinstance(item, Mapping):
                continue
            sid_raw = item.get("id") or item.get("showtimeId")
            dt_raw = item.get("showDateTimeUtc")
            if (
                sid_raw is None
                or isinstance(sid_raw, (bool, dict, list))
                or not isinstance(dt_raw, str)
            ):
                continue
            sid = str(sid_raw).strip()
            if not sid or not dt_raw.strip():
                continue
            try:
                starts_utc = _parse_utc_timestamp(dt_raw)
            except ValueError:
                continue
            starts_nyc = starts_utc.astimezone(NY_TZ)

            raw_attrs: list[str] = []
            for attr in item.get("attributes") or []:
                if isinstance(attr, Mapping):
                    val = attr.get("code") or attr.get("name")
                    if isinstance(val, str) and val.strip():
                        raw_attrs.append(val.strip())
                elif isinstance(attr, str) and attr.strip():
                    raw_attrs.append(attr.strip())
            raw_attrs = _dedupe_str_ci(raw_attrs)

            if self._dead_letter_path is not None:
                attr_res = attr_normalizer(
                    raw_attrs,
                    context=f"{theater.slug}:{sid}",
                    dead_letter_path=self._dead_letter_path,
                )
            else:
                attr_res = attr_normalizer(raw_attrs, context=f"{theater.slug}:{sid}")

            formats = list(attr_res.formats) if attr_res.formats else [FormatEnum.STANDARD]
            movie_title = str(item.get("movieName") or item.get("movieTitle") or "Unknown Movie").strip()
            movie_slug = str(
                item.get("movieSlug")
                or re.sub(r"[^a-z0-9]+", "-", movie_title.lower()).strip("-")
            ).strip()
            movie_id = _safe_int(item.get("movieId"))

            is_sold_out = _parse_bool_flag(item.get("isSoldOut"))
            status_raw = item.get("status")
            status_str = str(status_raw).strip() if status_raw is not None else None
            if status_str and status_str.lower() in _SOLD_OUT_STATUSES:
                is_sold_out = True

            auditorium_raw = item.get("auditorium")
            if isinstance(auditorium_raw, bool) or auditorium_raw is None:
                auditorium = None
            elif isinstance(auditorium_raw, int):
                auditorium = f"Auditorium {auditorium_raw}"
            elif isinstance(auditorium_raw, str):
                stripped_aud = auditorium_raw.strip()
                if not stripped_aud:
                    auditorium = None
                elif stripped_aud.isascii() and stripped_aud.isdigit():
                    auditorium = f"Auditorium {int(stripped_aud)}"
                else:
                    auditorium = stripped_aud
            else:
                auditorium = str(auditorium_raw).strip() or None

            candidate = ShowtimeCandidate(
                showtime_id=sid,
                movie_title=movie_title,
                movie_slug=movie_slug,
                movie_id=movie_id,
                theater_slug=theater.slug,
                theater_name=theater.name,
                borough=theater.borough,
                starts_at_utc=starts_utc,
                starts_at_nyc=starts_nyc,
                formats=formats,
                seating=list(attr_res.seating),
                amenities=list(attr_res.amenities),
                raw_attributes=raw_attrs,
                auditorium=auditorium,
                status=status_str,
                is_sold_out=is_sold_out,
                discount_matinee_message=item.get("discountMatineeMessage"),
                booking_url=f"https://www.amctheatres.com/showtimes/{sid}/seats",
            )
            candidates.append(candidate)

        if movie_query and movie_query.strip():
            candidates = [
                c
                for c in candidates
                if matches_movie_query(movie_query, c.movie_title, c.movie_slug)
            ]
        return candidates


def expand_requested_formats(formats: Sequence[FormatEnum]) -> set[FormatEnum]:
    """Expand FormatEnum.IMAX to include IMAX_LASER and IMAX_70MM."""
    expanded: set[FormatEnum] = set(formats)
    if FormatEnum.IMAX in expanded:
        expanded.update({FormatEnum.IMAX_LASER, FormatEnum.IMAX_70MM})
    return expanded


def filter_showtimes(
    candidates: Sequence[ShowtimeCandidate],
    query: ShowtimeQuery,
    *,
    exclude_sold_out: bool = True,
) -> list[ShowtimeCandidate]:
    """Stage 2 showtime-level filtering in America/New_York time."""
    has_fmt = bool(query.formats)
    has_seat = bool(query.seating)
    movie_q = query.movie_query.strip()

    filtered: list[ShowtimeCandidate] = []
    for candidate in candidates:
        if exclude_sold_out and candidate.is_sold_out:
            continue

        local_dt = candidate.starts_at_utc.astimezone(NY_TZ)
        local_date = local_dt.date()
        if not (query.start_date <= local_date <= query.end_date):
            continue

        if query.days_of_week is not None and local_dt.weekday() not in query.days_of_week:
            continue

        if query.time_window is not None:
            t_start, t_end = query.time_window
            local_time = local_dt.time()
            if t_start <= t_end:
                if not (t_start <= local_time <= t_end):
                    continue
            else:
                if not (local_time >= t_start or local_time <= t_end):
                    continue

        if movie_q and not matches_movie_query(movie_q, candidate.movie_title, candidate.movie_slug):
            continue

        if has_fmt or has_seat:
            cand_formats = set(candidate.formats)
            cand_seating = set(candidate.seating)
            if query.filter_mode == "STRICT_ALL":
                ok_fmt = all(format_matches(f, cand_formats) for f in query.formats)
                ok_seat = all(s in cand_seating for s in query.seating)
                if not (ok_fmt and ok_seat):
                    continue
            else:
                ok_fmt = (
                    any(format_matches(f, cand_formats) for f in query.formats)
                    if has_fmt
                    else False
                )
                ok_seat = any(s in cand_seating for s in query.seating) if has_seat else False
                if not (ok_fmt or ok_seat):
                    continue

        filtered.append(candidate)

    return filtered


def prime_time_affinity(dt_nyc: datetime) -> float:
    """Deterministic prime-time affinity in [0.0, 1.0] peaking at 19:30 NY time."""
    local_dt = dt_nyc.astimezone(NY_TZ) if dt_nyc.tzinfo else dt_nyc.replace(tzinfo=NY_TZ)
    hour = local_dt.hour + local_dt.minute / 60.0
    return max(0.0, 1.0 - abs(hour - 19.5) / 12.0)


def compute_format_priority_bonus(formats: Sequence[FormatEnum], registry: NYCRegistry) -> float:
    """Return highest format priority bonus from registry, with SCREENX/STANDARD fallbacks."""
    if not formats:
        return registry.format_priority_bonus.get(FormatEnum.STANDARD, 40.0)
    bonuses = [
        registry.format_priority_bonus.get(
            fmt, _FORMAT_FALLBACK_BONUS.get(fmt.value, 40.0)
        )
        for fmt in formats
    ]
    return max(bonuses) if bonuses else 40.0


def prioritize_showtimes(
    candidates: Sequence[ShowtimeCandidate],
    registry: NYCRegistry,
) -> list[ShowtimeCandidate]:
    """Order Stage 2 showtimes for Stage 3 seat-map fetching by format bonus and prime-time affinity."""
    scored_pairs: list[tuple[float, float, ShowtimeCandidate]] = []
    for candidate in candidates:
        f_bonus = compute_format_priority_bonus(candidate.formats, registry)
        p_affinity = prime_time_affinity(candidate.starts_at_nyc)
        priority_score = round(f_bonus + 10.0 * p_affinity, 4)
        updated = candidate.model_copy(update={"priority_score": priority_score})
        scored_pairs.append((f_bonus, p_affinity, updated))

    scored_pairs.sort(
        key=lambda item: (-item[0], -item[1], item[2].starts_at_nyc, item[2].showtime_id)
    )
    return [item[2] for item in scored_pairs]
