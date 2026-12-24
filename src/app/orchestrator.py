"""3-stage anti-bot funnel orchestrator and zero-scrape snapshot rescoring."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import date, timedelta
from typing import Any, Literal

import httpx

from src.app.cache_store import SNAPSHOTS_TTL_SECONDS, CacheStore
from src.config import Settings, load_settings
from src.discovery.movie_resolver import matches_movie_query
from src.discovery.registry import filter_theaters_for_query, load_registry, resolve_sightline_params
from src.discovery.showtime_fetcher import (
    BrowserPoolProtocol,
    OfficialAmcApiProvider,
    PlaywrightShowtimeProvider,
    RateGovernorProtocol,
    ShowtimeFetchError,
    ShowtimeProvider,
    WAFBlockedError,
    filter_showtimes,
    prioritize_showtimes,
)
from src.ingestion.browser_pool import BrowserPool, is_driver_disconnect_error
from src.ingestion.rate_governor import CircuitBreakerOpenError, RateGovernor
from src.ingestion.schema_guard import SchemaGuard
from src.ingestion.xhr_interceptor import SeatFetchRequest, stream_seat_maps
from src.models.schemas import (
    NY_TZ,
    EmptyResultDiagnostic,
    NYCRegistry,
    QuerySnapshot,
    ScoredShowtime,
    SearchProgressEvent,
    SeatMapPayload,
    ShowtimeCandidate,
    ShowtimeQuery,
)
from src.scoring.block_finder import find_blocks
from src.scoring.matrix_builder import build_seat_matrix
from src.scoring.ranker import rank_results, score_showtime
from src.scoring.sightline_scorer import score_matrix_for_showtime


def _is_stage2_recoverable_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            ShowtimeFetchError,
            WAFBlockedError,
            CircuitBreakerOpenError,
            TimeoutError,
            httpx.HTTPError,
        ),
    ):
        return True
    if type(exc).__module__.startswith("playwright"):
        return True
    return is_driver_disconnect_error(exc)


def _scored_sort_key(item: ScoredShowtime) -> tuple[float, float, Any, str]:
    return (
        -round(item.composite_score, 9),
        -round(item.block_score, 9),
        item.showtime.starts_at_nyc,
        item.showtime.showtime_id,
    )


def rescore_from_snapshot(
    snapshot: QuerySnapshot,
    *,
    min_sightline_score: float | None = None,
    group_by: Literal["rank", "date", "both"] | None = None,
) -> tuple[list[ScoredShowtime], EmptyResultDiagnostic | None]:
    """Re-filter and re-rank a stored QuerySnapshot with zero scraping or network calls."""
    updates: dict[str, Any] = {}
    if min_sightline_score is not None:
        updates["min_sightline_score"] = min_sightline_score
    if group_by is not None:
        updates["group_by"] = group_by
    effective_query = snapshot.query.model_copy(update=updates) if updates else snapshot.query
    return rank_results(snapshot.all_scored, effective_query, snapshot.funnel_stats)


class _RescoreDescriptor:
    """Allows `Orchestrator.rescore_from_snapshot` on both the class and an instance."""

    def __get__(self, instance: Orchestrator | None, owner: type[Orchestrator]) -> Any:
        if instance is None:
            return rescore_from_snapshot

        @functools.wraps(rescore_from_snapshot)
        def _bound(
            snapshot_or_hash: QuerySnapshot | str,
            *,
            min_sightline_score: float | None = None,
            group_by: Literal["rank", "date", "both"] | None = None,
        ) -> tuple[list[ScoredShowtime], EmptyResultDiagnostic | None]:
            if isinstance(snapshot_or_hash, str):
                view = instance.get_cached_view(
                    snapshot_or_hash,
                    min_sightline_score=min_sightline_score,
                    group_by=group_by,
                )
                if view is None:
                    raise KeyError(f"Snapshot not found or expired: {snapshot_or_hash}")
                return view[1], view[2]
            return rescore_from_snapshot(
                snapshot_or_hash,
                min_sightline_score=min_sightline_score,
                group_by=group_by,
            )

        return _bound


class Orchestrator:
    """Executes the 3-stage anti-bot funnel and persists TTL-cached snapshots."""

    rescore_from_snapshot = _RescoreDescriptor()

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        registry: NYCRegistry | None = None,
        cache_store: CacheStore | None = None,
        showtime_provider: ShowtimeProvider | None = None,
        fallback_showtime_provider: ShowtimeProvider | None = None,
        browser_pool: BrowserPoolProtocol | None = None,
        rate_governor: RateGovernorProtocol | None = None,
        rate_governor_factory: Callable[[int], RateGovernorProtocol] | None = None,
        schema_guard: SchemaGuard | None = None,
        seat_map_streamer: Callable[..., AsyncIterator[Any]] | None = None,
        seatmap_fetcher: Any | None = None,
        movie_resolver: Any | None = None,
        clock_fn: Callable[[], float] = time.time,
        snapshot_ttl_seconds: float = SNAPSHOTS_TTL_SECONDS,
    ) -> None:
        self._settings = settings if settings is not None else load_settings()
        self._registry = (
            registry if registry is not None else load_registry(self._settings.registry_path)
        )
        self._cache_store = cache_store
        self._owns_cache_store = cache_store is None
        self._showtime_provider = showtime_provider
        self._fallback_showtime_provider = fallback_showtime_provider
        self._browser_pool = browser_pool
        self._rate_governor = rate_governor
        self._rate_governor_factory = rate_governor_factory
        self._schema_guard = schema_guard
        self._seat_map_streamer = seat_map_streamer
        self._seatmap_fetcher = seatmap_fetcher
        self._movie_resolver = movie_resolver
        self._clock_fn = clock_fn
        self._snapshot_ttl_seconds = float(snapshot_ttl_seconds)

    @property
    def registry(self) -> NYCRegistry:
        return self._registry

    @property
    def settings(self) -> Settings:
        return self._settings

    def _get_cache_store(self) -> CacheStore:
        if self._cache_store is None:
            self._cache_store = CacheStore(
                self._settings.db_path,
                clock_fn=self._clock_fn,
                snapshot_ttl_seconds=self._snapshot_ttl_seconds,
            )
        return self._cache_store

    def _resolve_governor(self, max_seat_fetches: int) -> RateGovernorProtocol:
        if self._rate_governor is not None:
            return self._rate_governor
        if self._rate_governor_factory is not None:
            return self._rate_governor_factory(max_seat_fetches)
        return RateGovernor(max_seat_fetches=max_seat_fetches)

    async def close(self) -> None:
        if self._owns_cache_store and self._cache_store is not None:
            self._cache_store.close()
            self._cache_store = None

    async def __aenter__(self) -> Orchestrator:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    def _score_candidate(
        self,
        candidate: ShowtimeCandidate,
        payload: SeatMapPayload,
        query: ShowtimeQuery,
    ) -> ScoredShowtime | None:
        matrix = build_seat_matrix(payload)
        scored_matrix = score_matrix_for_showtime(
            matrix,
            candidate.theater_slug,
            candidate.formats,
            self._registry,
        )
        params = resolve_sightline_params(
            candidate.theater_slug,
            candidate.formats,
            self._registry,
        )
        blocks = find_blocks(
            scored_matrix,
            query.party_size,
            exclude_accessible=query.exclude_accessible,
            params=params,
        )
        return score_showtime(candidate, scored_matrix, blocks, self._registry)

    async def _resolve_movie_terms(self, query: ShowtimeQuery) -> tuple[str, ...]:
        terms = [query.movie_query]
        resolver = self._movie_resolver
        if resolver is None:
            return tuple(terms)
        resolve_fn = getattr(resolver, "resolve", None)
        if callable(resolve_fn):
            try:
                res = resolve_fn(query.movie_query, date_ny=query.start_date)
                if inspect.isawaitable(res):
                    res = await res
                resolved = getattr(res, "resolved", None)
                if resolved is not None:
                    name = getattr(resolved, "name", None)
                    slug = getattr(resolved, "slug", None)
                    if isinstance(name, str) and name.strip():
                        terms.append(name.strip())
                    if isinstance(slug, str) and slug.strip():
                        terms.append(slug.strip())
            except Exception:
                pass
        return tuple(dict.fromkeys(terms))

    def _candidate_matches_movie(
        self,
        candidate: ShowtimeCandidate,
        query: ShowtimeQuery,
        movie_terms: tuple[str, ...],
    ) -> bool:
        resolver = self._movie_resolver
        if resolver is not None:
            matches_fn = getattr(resolver, "matches", None)
            if callable(matches_fn):
                return bool(
                    matches_fn(query.movie_query, candidate.movie_title, candidate.movie_slug)
                )
        return any(
            matches_movie_query(term, candidate.movie_title, candidate.movie_slug)
            for term in movie_terms
        )

    def _save_snapshot(
        self,
        cache_store: CacheStore,
        query: ShowtimeQuery,
        all_scored: list[ScoredShowtime],
        funnel_stats: dict[str, int],
    ) -> QuerySnapshot:
        now = float(self._clock_fn())
        snapshot = QuerySnapshot(
            query_hash=query.query_hash(),
            query=query,
            all_scored=all_scored,
            funnel_stats=funnel_stats,
            created_at=now,
            expires_at=now + self._snapshot_ttl_seconds,
        )
        return cache_store.set_snapshot(snapshot, ttl_seconds=self._snapshot_ttl_seconds)

    async def run_search(
        self,
        query: ShowtimeQuery,
        *,
        fresh: bool = False,
        fresh_showtimes: bool = False,
    ) -> AsyncIterator[SearchProgressEvent]:
        """Execute the 3-stage anti-bot funnel and stream live SearchProgressEvents."""
        q_hash = query.query_hash()
        cache_store = self._get_cache_store()

        # ------------------------------------------------------------------
        # Stage 1: Static NYC Theater Capability Pruning (0 network calls)
        # ------------------------------------------------------------------
        surviving_theaters = filter_theaters_for_query(self._registry, query)
        s1_rem = len(surviving_theaters)
        yield SearchProgressEvent(
            stage="stage1",
            checked_count=0,
            total_to_check=0,
            matches_found=0,
            message=f"Stage 1: {s1_rem} NYC theater(s) matched venue/format filters.",
            query_hash=q_hash,
        )

        if s1_rem == 0:
            funnel_stats = {
                "stage1_theaters_remaining": 0,
                "stage2_showtimes_found": 0,
                "stage2_after_filters": 0,
                "stage3_fetches_attempted": 0,
                "stage3_threshold_filtered": 0,
            }
            results, diagnostic = rank_results([], query, funnel_stats)
            snapshot = self._save_snapshot(cache_store, query, [], funnel_stats)
            yield SearchProgressEvent(
                stage="complete",
                checked_count=0,
                total_to_check=0,
                matches_found=0,
                message=diagnostic.reason if diagnostic else "No matching theaters.",
                is_final=True,
                results=results,
                diagnostic=diagnostic,
                query_hash=q_hash,
                snapshot=snapshot,
            )
            return

        # ------------------------------------------------------------------
        # Stage 2: Date-Batched Showtime Sweep (30m SQLite cache)
        # ------------------------------------------------------------------
        span_days = (query.end_date - query.start_date).days + 1
        dates_ny = [query.start_date + timedelta(days=offset) for offset in range(span_days)]
        governor = self._resolve_governor(query.max_seat_fetches)

        internal_pool: BrowserPool | None = None

        def _get_or_create_pool() -> BrowserPoolProtocol:
            nonlocal internal_pool
            if self._browser_pool is not None:
                return self._browser_pool
            if internal_pool is None:
                internal_pool = BrowserPool.from_settings(self._settings)
            return internal_pool

        fallback_provider: ShowtimeProvider | None = self._fallback_showtime_provider
        if fallback_provider is None and self._showtime_provider is None and self._settings.amc_api_key:
            fallback_provider = OfficialAmcApiProvider(
                self._settings.amc_api_key,
                dead_letter_path=self._settings.dead_letter_dir / "attributes.log",
            )

        primary_provider: ShowtimeProvider | None = self._showtime_provider

        try:
            raw_candidates_by_id: dict[str, ShowtimeCandidate] = {}
            stage2_errors: list[str] = []
            consecutive_driver_errors = 0
            stage2_driver_aborted = False

            for theater in surviving_theaters:
                if stage2_driver_aborted:
                    break
                for date_ny in dates_ny:
                    is_open_fn = getattr(governor, "is_circuit_open", None)
                    if callable(is_open_fn) and is_open_fn(theater.slug):
                        stage2_errors.append(
                            f"{theater.slug} ({date_ny.isoformat()}): circuit breaker open"
                        )
                        break

                    cached_day = (
                        None
                        if fresh_showtimes
                        else cache_store.get_showtimes(theater.slug, date_ny)
                    )
                    if cached_day is not None:
                        for cand in cached_day:
                            raw_candidates_by_id[cand.showtime_id] = cand
                        continue

                    if primary_provider is None:
                        primary_provider = PlaywrightShowtimeProvider(
                            browser_pool=_get_or_create_pool(),
                            rate_governor=governor,
                            dead_letter_path=self._settings.dead_letter_dir / "attributes.log",
                            headless=self._settings.headless,
                        )

                    fetched: list[ShowtimeCandidate] | None = None
                    try:
                        # Always fetch theater-wide showtimes (movie_query=None) so
                        # showtimes_cache stays reusable across distinct movie queries.
                        fetched = await primary_provider.fetch_theater_showtimes(
                            theater,
                            date_ny,
                            movie_query=None,
                        )
                        consecutive_driver_errors = 0
                    except Exception as primary_exc:
                        if not _is_stage2_recoverable_error(primary_exc):
                            raise
                        if fallback_provider is not None:
                            try:
                                fetched = await fallback_provider.fetch_theater_showtimes(
                                    theater,
                                    date_ny,
                                    movie_query=None,
                                )
                                consecutive_driver_errors = 0
                            except Exception as fallback_exc:
                                if not _is_stage2_recoverable_error(fallback_exc):
                                    raise
                                stage2_errors.append(
                                    f"{theater.slug} ({date_ny.isoformat()}): {primary_exc}; "
                                    f"fallback failed: {fallback_exc}"
                                )
                                if is_driver_disconnect_error(primary_exc):
                                    consecutive_driver_errors += 1
                        else:
                            stage2_errors.append(
                                f"{theater.slug} ({date_ny.isoformat()}): {primary_exc}"
                            )
                            if is_driver_disconnect_error(primary_exc):
                                consecutive_driver_errors += 1
                        if consecutive_driver_errors >= 2:
                            stage2_driver_aborted = True
                            break

                    if fetched is not None:
                        cache_store.set_showtimes(theater.slug, date_ny, fetched)
                        for cand in fetched:
                            raw_candidates_by_id[cand.showtime_id] = cand

                    if callable(is_open_fn) and is_open_fn(theater.slug):
                        break

            movie_terms = await self._resolve_movie_terms(query)
            in_range_movie_matched = [
                cand
                for cand in raw_candidates_by_id.values()
                if query.start_date <= cand.starts_at_utc.astimezone(NY_TZ).date() <= query.end_date
                and self._candidate_matches_movie(cand, query, movie_terms)
            ]
            stage2_showtimes_found = len(in_range_movie_matched)

            # Use resolved canonical movie title for filter_showtimes if movie_resolver expanded an alias
            if len(movie_terms) > 1:
                resolved_matches: list[ShowtimeCandidate] = []
                seen_resolved_ids: set[str] = set()
                for term in movie_terms:
                    filter_q = (
                        query
                        if term == query.movie_query
                        else query.model_copy(update={"movie_query": term})
                    )
                    for cand in filter_showtimes(
                        in_range_movie_matched, filter_q, exclude_sold_out=True
                    ):
                        if cand.showtime_id not in seen_resolved_ids:
                            seen_resolved_ids.add(cand.showtime_id)
                            resolved_matches.append(cand)
                filtered = resolved_matches
            elif self._movie_resolver is not None and callable(
                getattr(self._movie_resolver, "matches", None)
            ):
                # Custom movie_resolver.matches already verified movie matching above
                filtered = []
                for cand in in_range_movie_matched:
                    temp_q = query.model_copy(update={"movie_query": cand.movie_title or query.movie_query})
                    filtered.extend(filter_showtimes([cand], temp_q, exclude_sold_out=True))
            else:
                filtered = filter_showtimes(in_range_movie_matched, query, exclude_sold_out=True)

            stage2_after_filters = len(filtered)
            prioritized = prioritize_showtimes(filtered, self._registry)

            # Partition Stage 3 into cached hits vs uncached fetches (capped at max_seat_fetches)
            cached_hits: list[tuple[ShowtimeCandidate, SeatMapPayload]] = []
            uncached: list[ShowtimeCandidate] = []
            if stage2_after_filters > 0:
                if fresh:
                    uncached = list(prioritized)
                else:
                    for cand in prioritized:
                        cached_payload = cache_store.get_seatmap(cand.showtime_id)
                        if cached_payload is not None:
                            cached_hits.append((cand, cached_payload))
                        else:
                            uncached.append(cand)

            to_fetch = uncached[: query.max_seat_fetches]
            total_to_check = len(cached_hits) + len(to_fetch)

            yield SearchProgressEvent(
                stage="stage2",
                checked_count=0,
                total_to_check=total_to_check,
                matches_found=0,
                message=(
                    f"Stage 2: {stage2_after_filters} showtime(s) after filters "
                    f"({len(cached_hits)} cached, {len(to_fetch)} to inspect)."
                ),
                query_hash=q_hash,
            )

            if stage2_after_filters == 0:
                funnel_stats = {
                    "stage1_theaters_remaining": s1_rem,
                    "stage2_showtimes_found": stage2_showtimes_found,
                    "stage2_after_filters": 0,
                    "stage3_fetches_attempted": 0,
                    "stage3_threshold_filtered": 0,
                }
                results, diagnostic = rank_results([], query, funnel_stats)
                if diagnostic is not None and stage2_errors and stage2_showtimes_found == 0:
                    diagnostic = diagnostic.model_copy(
                        update={
                            "reason": (
                                f"{diagnostic.reason} "
                                f"({len(stage2_errors)} Stage 2 fetch error(s), e.g. {stage2_errors[0]})"
                            ),
                            "suggestion": (
                                f"{diagnostic.suggestion} Check connectivity/WAF errors and retry."
                            ),
                        }
                    )
                snapshot = self._save_snapshot(cache_store, query, [], funnel_stats)
                yield SearchProgressEvent(
                    stage="complete",
                    checked_count=0,
                    total_to_check=0,
                    matches_found=0,
                    message=diagnostic.reason if diagnostic else "No matching showtimes.",
                    is_final=True,
                    results=results,
                    diagnostic=diagnostic,
                    query_hash=q_hash,
                    snapshot=snapshot,
                )
                return

            # ------------------------------------------------------------------
            # Stage 3: Cached-First + Bounded Streaming Seat-Map Interception
            # ------------------------------------------------------------------
            checked_count = 0
            matches_found = 0
            latest_match: ScoredShowtime | None = None
            all_scored: list[ScoredShowtime] = []
            stage3_errors: list[str] = []

            # 3a. Score cached seat maps first without touching RateGovernor or max_seat_fetches
            for cand, payload in cached_hits:
                checked_count += 1
                scored = self._score_candidate(cand, payload, query)
                if scored is not None:
                    all_scored.append(scored)
                    if scored.block_score >= query.min_sightline_score:
                        matches_found += 1
                        latest_match = scored
                yield SearchProgressEvent(
                    stage="stage3",
                    checked_count=checked_count,
                    total_to_check=total_to_check,
                    matches_found=matches_found,
                    latest_match=latest_match,
                    message=(
                        f"Scored cached {cand.theater_name} "
                        f"({checked_count}/{total_to_check})"
                    ),
                    query_hash=q_hash,
                )

            # 3b. Stream uncached seat maps up to max_seat_fetches
            streamed_attempts = 0
            if to_fetch:
                candidates_by_id = {c.showtime_id: c for c in to_fetch}
                requests = [
                    SeatFetchRequest(
                        showtime_id=c.showtime_id,
                        theater_slug=c.theater_slug,
                        url=c.booking_url or None,
                        theatre_name=c.theater_name,
                        auditorium=c.auditorium,
                        attributes=tuple(c.raw_attributes),
                    )
                    for c in to_fetch
                ]
                guard = self._schema_guard or SchemaGuard(
                    dead_letter_dir=self._settings.dead_letter_dir
                )

                if self._seatmap_fetcher is not None:
                    streamer = (
                        self._seatmap_fetcher.stream
                        if hasattr(self._seatmap_fetcher, "stream")
                        else self._seatmap_fetcher
                    )
                    pool_arg: Any = self._browser_pool
                elif self._seat_map_streamer is not None:
                    streamer = self._seat_map_streamer
                    pool_arg = self._browser_pool
                else:
                    streamer = stream_seat_maps
                    pool_arg = _get_or_create_pool()

                async with contextlib.aclosing(
                    streamer(requests, pool_arg, governor, guard)
                ) as stream:
                    async for res in stream:
                        checked_count += 1
                        streamed_attempts += 1
                        res_err = getattr(res, "error", None)
                        res_payload = getattr(res, "payload", None)
                        sid = str(getattr(res, "showtime_id", ""))

                        if res_err is None and res_payload is not None:
                            cache_store.set_seatmap(sid, res_payload)
                            cand = candidates_by_id.get(sid)
                            if cand is not None:
                                scored = self._score_candidate(cand, res_payload, query)
                                if scored is not None:
                                    all_scored.append(scored)
                                    if scored.block_score >= query.min_sightline_score:
                                        matches_found += 1
                                        latest_match = scored
                            msg = f"Checked seat map {sid} ({checked_count}/{total_to_check})"
                        else:
                            err_desc = str(res_err) if res_err is not None else "empty payload"
                            stage3_errors.append(f"{sid or 'unknown'}: {err_desc}")
                            msg = (
                                f"Seat map fetch failed for {sid or 'unknown'} "
                                f"({checked_count}/{total_to_check})"
                            )

                        yield SearchProgressEvent(
                            stage="stage3",
                            checked_count=checked_count,
                            total_to_check=total_to_check,
                            matches_found=matches_found,
                            latest_match=latest_match,
                            message=msg,
                            query_hash=q_hash,
                        )

            all_scored.sort(key=_scored_sort_key)
            threshold_filtered = sum(
                1 for item in all_scored if item.block_score < query.min_sightline_score
            )
            fetches_attempted = len(cached_hits) + max(streamed_attempts, len(to_fetch) if stage3_errors else streamed_attempts)
            if checked_count > 0:
                fetches_attempted = checked_count

            funnel_stats = {
                "stage1_theaters_remaining": s1_rem,
                "stage2_showtimes_found": stage2_showtimes_found,
                "stage2_after_filters": stage2_after_filters,
                "stage3_fetches_attempted": fetches_attempted,
                "stage3_threshold_filtered": threshold_filtered,
            }
            results, diagnostic = rank_results(all_scored, query, funnel_stats)
            if diagnostic is not None and not all_scored and stage3_errors:
                diagnostic = diagnostic.model_copy(
                    update={
                        "reason": (
                            f"{diagnostic.reason} "
                            f"({len(stage3_errors)} seat-map fetch error(s), e.g. {stage3_errors[0]})"
                        ),
                        "suggestion": (
                            "Retry with --fresh later or inspect dead-letter / WAF logs."
                        ),
                    }
                )

            snapshot = self._save_snapshot(cache_store, query, all_scored, funnel_stats)
            yield SearchProgressEvent(
                stage="complete",
                checked_count=checked_count,
                total_to_check=total_to_check,
                matches_found=len(results),
                latest_match=results[0] if results else latest_match,
                message=(
                    f"Complete: {len(results)} qualifying showtime(s)."
                    if results
                    else (diagnostic.reason if diagnostic else "Complete: 0 qualifying showtimes.")
                ),
                is_final=True,
                results=results,
                diagnostic=diagnostic,
                query_hash=q_hash,
                snapshot=snapshot,
            )
        finally:
            if internal_pool is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(internal_pool.close(), timeout=15.0)

    async def search(
        self,
        query: ShowtimeQuery,
        *,
        fresh: bool = False,
        fresh_showtimes: bool = False,
    ) -> SearchProgressEvent:
        """Run the 3-stage funnel to completion and return the final SearchProgressEvent."""
        final_event: SearchProgressEvent | None = None
        async with contextlib.aclosing(
            self.run_search(query, fresh=fresh, fresh_showtimes=fresh_showtimes)
        ) as stream:
            async for event in stream:
                final_event = event
        if final_event is None:
            raise RuntimeError("Orchestrator.run_search exited without emitting a final event")
        return final_event

    def get_cached_view(
        self,
        query_hash: str,
        *,
        min_sightline_score: float | None = None,
        group_by: Literal["rank", "date", "both"] | None = None,
    ) -> tuple[QuerySnapshot, list[ScoredShowtime], EmptyResultDiagnostic | None] | None:
        """Load a stored QuerySnapshot by full or short hash and re-score with zero network calls."""
        cache_store = self._get_cache_store()
        snapshot = cache_store.get_snapshot(query_hash)
        if snapshot is None:
            snapshot = cache_store.get_snapshot_by_short_hash(query_hash)
        if snapshot is None:
            return None
        results, diagnostic = rescore_from_snapshot(
            snapshot,
            min_sightline_score=min_sightline_score,
            group_by=group_by,
        )
        return snapshot, results, diagnostic


__all__ = [
    "Orchestrator",
    "rescore_from_snapshot",
]
