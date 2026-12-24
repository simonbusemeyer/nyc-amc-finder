from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date, datetime
from difflib import SequenceMatcher
from enum import Enum
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

NY_TZ = ZoneInfo("America/New_York")

_NEXT_F_PUSH_RE = re.compile(r"self\.__next_f\.push\(\s*\[\s*(\d+)\s*,")
_RSC_LINE_RE = re.compile(r"^([0-9a-fA-F]+):(.*)$")
_RSC_REF_RE = re.compile(r"^\$([0-9a-fA-F]+)$")
_TRAILING_SLUG_ID_RE = re.compile(r"-(\d{4,})$")
_JSON_PASSTHROUGH_ESCAPES = frozenset({'"', "\\", "/", "b", "f", "n", "r", "t"})
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class MatchKind(str, Enum):
    EXACT_SLUG = "exact_slug"
    EXACT_ID = "exact_id"
    EXACT_TITLE = "exact_title"
    SUBSTRING = "substring"
    FUZZY = "fuzzy"


class MovieCandidate(BaseModel):
    name: str
    slug: str
    movie_id: int | None = None
    match_score: float = Field(default=1.0, ge=0.0, le=1.0)
    match_kind: MatchKind = MatchKind.EXACT_TITLE


class MovieResolutionResult(BaseModel):
    query: str
    resolved: MovieCandidate | None = None
    candidates: list[MovieCandidate] = Field(default_factory=list)
    is_ambiguous: bool = False
    source: Literal["rsc", "amc_api", "catalog", "none"] = "none"


def _translate_js_string_inner(raw_inner: str) -> str:
    """Translate JS string escape sequences into a valid JSON string interior."""
    out: list[str] = []
    j = 0
    m = len(raw_inner)
    while j < m:
        ch = raw_inner[j]
        if ch != "\\":
            if ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}")
            else:
                out.append(ch)
            j += 1
            continue

        if j + 1 >= m:
            out.append("\\\\")
            break

        nxt = raw_inner[j + 1]
        if nxt in _JSON_PASSTHROUGH_ESCAPES:
            out.append("\\" + nxt)
            j += 2
        elif nxt == "u":
            if j + 2 < m and raw_inner[j + 2] == "{":
                end_brace = raw_inner.find("}", j + 3)
                if end_brace != -1:
                    hex_body = raw_inner[j + 3 : end_brace]
                    if hex_body and all(c in _HEX_DIGITS for c in hex_body):
                        cp = int(hex_body, 16)
                        if 0 <= cp <= 0x10FFFF:
                            out.append(json.dumps(chr(cp))[1:-1])
                            j = end_brace + 1
                            continue
            if j + 6 <= m and all(c in _HEX_DIGITS for c in raw_inner[j + 2 : j + 6]):
                out.append(raw_inner[j : j + 6])
                j += 6
            else:
                out.append("u")
                j += 2
        elif (
            nxt == "x"
            and j + 4 <= m
            and raw_inner[j + 2] in _HEX_DIGITS
            and raw_inner[j + 3] in _HEX_DIGITS
        ):
            out.append(f"\\u00{raw_inner[j + 2 : j + 4]}")
            j += 4
        elif nxt == "v":
            out.append("\\u000b")
            j += 2
        elif nxt == "0" and not (j + 2 < m and raw_inner[j + 2].isdigit()):
            out.append("\\u0000")
            j += 2
        elif nxt == "\r":
            j += 3 if (j + 2 < m and raw_inner[j + 2] == "\n") else 2
        elif nxt == "\n":
            j += 2
        else:
            out.append(nxt)
            j += 2
    return "".join(out)


def _scan_js_string_literal(text: str, start_quote_idx: int) -> tuple[str, int] | None:
    """Fallback scanner when a JS string literal contains non-JSON escapes like \\' or \\xNN."""
    if start_quote_idx >= len(text) or text[start_quote_idx] != '"':
        return None
    i = start_quote_idx + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            raw_inner = text[start_quote_idx + 1 : i]
            json_safe = _translate_js_string_inner(raw_inner)
            try:
                decoded = json.loads(f'"{json_safe}"')
            except json.JSONDecodeError:
                decoded = json_safe
            return decoded, i + 1
        i += 1
    return None


def extract_next_f_chunks(html: str) -> list[str]:
    """Extract and unescape string payloads from Next.js App Router self.__next_f.push calls."""
    chunks: list[str] = []
    decoder = json.JSONDecoder()
    n = len(html)

    for match in _NEXT_F_PUSH_RE.finditer(html):
        idx = match.end()
        while idx < n and html[idx].isspace():
            idx += 1
        if idx >= n or html[idx] != '"':
            continue
        try:
            decoded, _ = decoder.raw_decode(html, idx)
            if isinstance(decoded, str):
                chunks.append(decoded)
        except json.JSONDecodeError:
            fallback = _scan_js_string_literal(html, idx)
            if fallback is not None:
                chunks.append(fallback[0])

    return chunks


def _scan_raw_json_values(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    roots: list[Any] = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in "{[":
            try:
                obj, next_idx = decoder.raw_decode(text, idx)
                roots.append(obj)
                idx = next_idx
                continue
            except json.JSONDecodeError:
                pass
        idx += 1
    return roots


def parse_rsc_flight_stream(chunks: Sequence[str]) -> tuple[dict[str, Any], list[Any]]:
    """Parse Next.js RSC flight lines into a chunk_map and list of parsed JSON roots."""
    chunk_map: dict[str, Any] = {}
    roots: list[Any] = []
    decoder = json.JSONDecoder()

    joined = "".join(chunks)
    if not joined.strip():
        return chunk_map, roots

    matched_lines = False
    for line in joined.splitlines():
        remainder = line.strip()
        while remainder:
            m = _RSC_LINE_RE.match(remainder)
            if not m:
                break
            chunk_id, payload_str = m.group(1), m.group(2).lstrip()
            if not payload_str:
                break
            # Skip Next.js module/hint/text/error/debug rows like I[...], HL[...], T..., E{...}, D{...}
            if payload_str[0] not in '{["-0123456789tfn':
                break
            try:
                obj, end_idx = decoder.raw_decode(payload_str, 0)
            except json.JSONDecodeError:
                break
            tail = payload_str[end_idx:]
            if (
                payload_str[0] in "tfn"
                and tail
                and not tail[0].isspace()
                and not _RSC_LINE_RE.match(tail)
            ):
                break
            chunk_map[chunk_id] = obj
            roots.append(obj)
            matched_lines = True
            remainder = tail.lstrip()

    if not matched_lines:
        roots.extend(_scan_raw_json_values(joined))

    return chunk_map, roots


def resolve_rsc_refs(
    obj: Any,
    chunk_map: Mapping[str, Any],
    _seen: frozenset[str] | None = None,
) -> Any:
    """Resolve $<hex_id> RSC references recursively with cycle protection."""
    seen = frozenset() if _seen is None else _seen
    if isinstance(obj, str):
        m = _RSC_REF_RE.match(obj)
        if m:
            ref_id = m.group(1)
            if ref_id in chunk_map and ref_id not in seen:
                return resolve_rsc_refs(chunk_map[ref_id], chunk_map, seen | {ref_id})
        return obj
    if isinstance(obj, list):
        return [resolve_rsc_refs(item, chunk_map, seen) for item in obj]
    if isinstance(obj, dict):
        return {k: resolve_rsc_refs(v, chunk_map, seen) for k, v in obj.items()}
    return obj


def _is_theatre_dict(node: Mapping[str, Any]) -> bool:
    return any(
        key in node
        for key in ("theatreId", "postalCode", "stateCode", "marketName", "showtimes_url")
    )


def _is_attribute_or_showtime_dict(node: Mapping[str, Any]) -> bool:
    if "showtimeId" in node:
        return True
    if "node" in node:
        return True
    if "code" in node and "movieId" not in node:
        return True
    return False


def _extract_movie_id(node: Mapping[str, Any], slug: str) -> int | None:
    raw_id = node.get("movieId")
    if raw_id is not None and not isinstance(raw_id, bool):
        if isinstance(raw_id, int):
            return raw_id
        if isinstance(raw_id, float):
            if raw_id.is_integer():
                return int(raw_id)
        elif isinstance(raw_id, str):
            stripped = raw_id.strip()
            if stripped:
                try:
                    return int(stripped)
                except ValueError:
                    pass
    m = _TRAILING_SLUG_ID_RE.search(slug)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def extract_movies_from_rsc_html(html: str) -> list[MovieCandidate]:
    """Extract movie index entries from Next.js RSC HTML (or raw JSON for tests)."""
    chunks = extract_next_f_chunks(html)
    chunk_map, roots = parse_rsc_flight_stream(chunks)
    if chunk_map:
        roots = [resolve_rsc_refs(root, chunk_map) for root in roots]

    if not roots and html.lstrip().startswith(("{", "[")):
        roots = _scan_raw_json_values(html)

    by_slug: dict[str, MovieCandidate] = {}

    def _walk(node: Any, parent_key: str = "", seen_refs: frozenset[str] = frozenset()) -> None:
        if isinstance(node, str):
            m = _RSC_REF_RE.match(node)
            if m and m.group(1) in chunk_map and m.group(1) not in seen_refs:
                ref_id = m.group(1)
                _walk(chunk_map[ref_id], parent_key, seen_refs | {ref_id})
            return

        if isinstance(node, list):
            for item in node:
                _walk(item, parent_key, seen_refs)
            return

        if not isinstance(node, dict):
            return

        slug = node.get("slug")
        title = node.get("name") or node.get("title")
        if (
            isinstance(slug, str)
            and slug.strip()
            and not _RSC_REF_RE.match(slug.strip())
            and isinstance(title, str)
            and title.strip()
            and not _RSC_REF_RE.match(title.strip())
            and not _is_theatre_dict(node)
            and not _is_attribute_or_showtime_dict(node)
        ):
            has_positive_signal = (
                "movieId" in node
                or bool(_TRAILING_SLUG_ID_RE.search(slug))
                or parent_key.lower() in {"movies", "movielist", "movie"}
                or "runTime" in node
                or "mpaaRating" in node
            )
            if has_positive_signal:
                slug_clean = slug.strip()
                slug_key = slug_clean.lower()
                movie_id = _extract_movie_id(node, slug_clean)
                candidate = MovieCandidate(
                    name=title.strip(),
                    slug=slug_clean,
                    movie_id=movie_id,
                    match_score=1.0,
                    match_kind=MatchKind.EXACT_TITLE,
                )
                existing = by_slug.get(slug_key)
                if existing is None or (existing.movie_id is None and candidate.movie_id is not None):
                    by_slug[slug_key] = candidate

        for key, value in node.items():
            _walk(value, key, seen_refs)

    for root in roots:
        _walk(root)

    return list(by_slug.values())


def normalize_movie_text(text: str) -> str:
    """Unicode-normalize, strip apostrophes/accents, and collapse punctuation to spaces."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    no_apostrophes = ascii_ish.replace("'", "").replace("’", "").replace("`", "")
    alnum_spaced = re.sub(r"[^a-zA-Z0-9]+", " ", no_apostrophes)
    return re.sub(r"\s+", " ", alnum_spaced).strip().lower()


def strip_slug_id(slug: str) -> str:
    """Strip trailing numeric movie ID from an AMC slug and normalize."""
    stripped = _TRAILING_SLUG_ID_RE.sub("", slug.strip())
    return normalize_movie_text(stripped)


def score_movie_match(query: str, movie: MovieCandidate) -> tuple[float, MatchKind]:
    """Score how well a movie candidate matches the user's movie_query."""
    q_raw = query.strip().lower()
    q_norm = normalize_movie_text(query)
    m_norm = normalize_movie_text(movie.name)
    s_norm = strip_slug_id(movie.slug)

    slug_clean = movie.slug.strip().lower()
    if q_raw and ((slug_clean and q_raw == slug_clean) or (q_norm and q_norm == s_norm)):
        return (1.0, MatchKind.EXACT_SLUG)

    if (
        q_raw.isascii()
        and q_raw.isdigit()
        and movie.movie_id is not None
        and int(q_raw) == movie.movie_id
    ):
        return (0.99, MatchKind.EXACT_ID)

    if q_norm and q_norm == m_norm:
        return (0.98, MatchKind.EXACT_TITLE)

    if len(q_norm) >= 3 and (
        re.search(rf"\b{re.escape(q_norm)}\b", m_norm) or q_norm in m_norm
    ):
        coverage = len(q_norm) / max(len(m_norm), 1)
        prefix_bonus = 0.04 if m_norm.startswith(q_norm) else 0.0
        word_bonus = 0.03 if re.search(rf"\b{re.escape(q_norm)}\b", m_norm) else 0.0
        score = min(0.94, 0.78 + 0.12 * coverage + prefix_bonus + word_bonus)
        return (round(score, 4), MatchKind.SUBSTRING)

    q_tokens = set(q_norm.split())
    m_tokens = set(m_norm.split())
    token_recall = len(q_tokens & m_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
    seq_ratio = SequenceMatcher(None, q_norm, m_norm).ratio() if q_norm and m_norm else 0.0
    fuzzy_score = min(0.79, 0.55 * token_recall + 0.45 * seq_ratio)
    return (round(fuzzy_score, 4), MatchKind.FUZZY)


def matches_movie_query(
    query: str,
    movie_title: str,
    movie_slug: str = "",
    *,
    min_score: float = 0.55,
) -> bool:
    """Shared movie matching predicate for Stage 2 showtime filtering and MovieResolver."""
    if not query.strip():
        return True
    candidate = MovieCandidate(
        name=movie_title,
        slug=movie_slug or normalize_movie_text(movie_title).replace(" ", "-"),
        movie_id=_extract_movie_id({}, movie_slug) if movie_slug else None,
    )
    score, _ = score_movie_match(query, candidate)
    return score >= min_score


class MovieResolver:
    """Resolve user movie_query strings to canonical AMC movie title + slug."""

    def __init__(
        self,
        *,
        html_fetcher: Callable[[str], Awaitable[str]] | None = None,
        amc_api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        catalog_theater_slug: str = "amc-lincoln-square-13",
        min_score: float = 0.50,
    ) -> None:
        self._html_fetcher = html_fetcher
        self._amc_api_key = amc_api_key.strip() if amc_api_key and amc_api_key.strip() else None
        self._http_client = http_client
        self._catalog_theater_slug = catalog_theater_slug
        self._min_score = min_score

    def resolve_from_catalog(
        self,
        query: str,
        catalog: Sequence[MovieCandidate],
        *,
        source: Literal["rsc", "amc_api", "catalog", "none"] = "catalog",
    ) -> MovieResolutionResult:
        scored: list[MovieCandidate] = []
        for entry in catalog:
            score, kind = score_movie_match(query, entry)
            if score >= self._min_score:
                scored.append(
                    entry.model_copy(update={"match_score": score, "match_kind": kind})
                )

        scored.sort(key=lambda c: (-c.match_score, len(c.name), c.name))
        if not scored:
            return MovieResolutionResult(
                query=query,
                resolved=None,
                candidates=[],
                is_ambiguous=False,
                source=source if catalog else "none",
            )

        exact_kinds = {MatchKind.EXACT_SLUG, MatchKind.EXACT_ID, MatchKind.EXACT_TITLE}
        is_ambiguous = (
            len(scored) >= 2
            and scored[0].match_kind not in exact_kinds
            and (scored[0].match_score - scored[1].match_score) <= 0.05
        )
        return MovieResolutionResult(
            query=query,
            resolved=scored[0],
            candidates=scored,
            is_ambiguous=is_ambiguous,
            source=source,
        )

    def resolve_from_html(self, query: str, html: str) -> MovieResolutionResult:
        catalog = extract_movies_from_rsc_html(html)
        return self.resolve_from_catalog(query, catalog, source="rsc")

    async def _fetch_html_standalone(self, url: str) -> str:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                channel="chrome",
                headless=True,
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
                await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
                return await page.content()
            finally:
                await browser.close()

    async def _resolve_via_amc_api(self, query: str) -> MovieResolutionResult:
        assert self._amc_api_key is not None
        url = "https://api.amctheatres.com/v2/movies/views/now-playing"
        headers = {"X-AMC-Vendor-Key": self._amc_api_key, "Accept": "application/json"}

        close_client = False
        client = self._http_client
        if client is None:
            client = httpx.AsyncClient(timeout=20.0)
            close_client = True

        try:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if close_client:
                await client.aclose()

        raw_movies = payload.get("_embedded", {}).get("movies", [])
        catalog: list[MovieCandidate] = []
        for item in raw_movies:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "").strip()
            slug = str(item.get("slug") or "").strip()
            if not name or not slug:
                continue
            movie_id = _extract_movie_id({"movieId": item.get("id")}, slug)
            catalog.append(MovieCandidate(name=name, slug=slug, movie_id=movie_id))

        return self.resolve_from_catalog(query, catalog, source="amc_api")

    async def resolve(
        self,
        query: str,
        *,
        date_ny: date | None = None,
    ) -> MovieResolutionResult:
        target_date = date_ny or datetime.now(NY_TZ).date()
        url = (
            f"https://www.amctheatres.com/movie-theatres/new-york-city/"
            f"{self._catalog_theater_slug}/showtimes?date={target_date.isoformat()}"
        )

        if self._html_fetcher is not None:
            html = await self._html_fetcher(url)
            return self.resolve_from_html(query, html)

        if self._amc_api_key is not None:
            return await self._resolve_via_amc_api(query)

        html = await self._fetch_html_standalone(url)
        return self.resolve_from_html(query, html)
