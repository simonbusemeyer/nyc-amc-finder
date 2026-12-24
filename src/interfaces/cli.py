"""Typer + Rich CLI entrypoint (`amc`) for NYC AMC Showtime & Sightline Finder."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from datetime import datetime
from typing import Annotated, Any, Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.live import Live
from rich.table import Table

from src.app.cache_store import CacheStore
from src.app.orchestrator import Orchestrator
from src.app.presenter import render_cli, render_progress
from src.config import Settings, load_settings
from src.discovery.registry import filter_theaters_for_query, load_registry
from src.ingestion.xhr_interceptor import stream_seat_maps
from src.interfaces.query_parser import (
    parse_date_arg,
    parse_dow_tokens,
    parse_format_token,
    parse_group_by,
    parse_seating_token,
    parse_time_window,
    split_csv_tokens,
)
from src.interfaces.telegram_bot import run_telegram_bot
from src.models.schemas import NY_TZ, SearchProgressEvent, ShowtimeQuery

_DEFAULT_STREAM_SEAT_MAPS = stream_seat_maps

app = typer.Typer(
    name="amc",
    help="NYC AMC Showtime & Sightline Finder (CLI + private Telegram Bot).",
    no_args_is_help=True,
    add_completion=False,
)


def _default_showtime_provider_factory(settings: Settings) -> Any | None:
    del settings
    return None


def _default_seatmap_fetcher_factory(settings: Settings) -> Any | None:
    del settings
    return None


def _default_cache_store_factory(settings: Settings) -> CacheStore:
    return CacheStore(settings.db_path)


def _call_factory(factory: Any, settings: Settings) -> Any:
    try:
        return factory(settings)
    except TypeError:
        return factory()


def _default_orchestrator_factory(
    settings: Settings,
    *,
    cache_store: CacheStore | None = None,
) -> Orchestrator:
    sp = _call_factory(showtime_provider_factory, settings)
    sf = _call_factory(seatmap_fetcher_factory, settings)
    cs = cache_store if cache_store is not None else _call_factory(cache_store_factory, settings)

    kwargs: dict[str, Any] = {
        "settings": settings,
        "cache_store": cs,
    }
    if sp is not None:
        kwargs["showtime_provider"] = sp
    if sf is not None:
        kwargs["seatmap_fetcher"] = sf
    elif stream_seat_maps is not _DEFAULT_STREAM_SEAT_MAPS:
        kwargs["seat_map_streamer"] = stream_seat_maps

    return Orchestrator(**kwargs)


showtime_provider_factory: Any = _default_showtime_provider_factory
seatmap_fetcher_factory: Any = _default_seatmap_fetcher_factory
cache_store_factory: Any = _default_cache_store_factory
orchestrator_factory: Any = _default_orchestrator_factory


def _make_console() -> Console:
    no_color = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM") == "dumb"
    return Console(no_color=no_color, soft_wrap=False)


def _build_orchestrator_and_cache(settings: Settings) -> tuple[Orchestrator, CacheStore | None, bool]:
    owns_cache = cache_store_factory is _default_cache_store_factory
    cache = _call_factory(cache_store_factory, settings)
    if orchestrator_factory is _default_orchestrator_factory:
        orch = _default_orchestrator_factory(settings, cache_store=cache)
    else:
        try:
            orch = orchestrator_factory(settings, cache_store=cache)
        except TypeError:
            try:
                orch = orchestrator_factory(settings)
            except TypeError:
                orch = orchestrator_factory()
    return orch, cache, owns_cache


async def _execute_search(
    orch: Orchestrator,
    query: ShowtimeQuery,
    *,
    fresh: bool,
    fresh_showtimes: bool,
    console: Console,
    show_live: bool,
) -> SearchProgressEvent:
    final_event: SearchProgressEvent | None = None

    if show_live:
        initial = SearchProgressEvent(
            stage="stage1",
            message=f"Starting NYC AMC search for '{query.movie_query}'...",
            query_hash=query.query_hash(),
        )
        with Live(render_progress(initial), console=console, refresh_per_second=8, transient=True) as live:
            async with contextlib.aclosing(
                orch.run_search(query, fresh=fresh, fresh_showtimes=fresh_showtimes)
            ) as stream:
                async for event in stream:
                    live.update(render_progress(event))
                    if event.is_final:
                        final_event = event
    else:
        async with contextlib.aclosing(
            orch.run_search(query, fresh=fresh, fresh_showtimes=fresh_showtimes)
        ) as stream:
            async for event in stream:
                if event.is_final:
                    final_event = event

    if final_event is None:
        raise RuntimeError("Search stream terminated without a final event.")
    return final_event


@app.command("search")
def search_cmd(
    movie: Annotated[str, typer.Argument(help="Movie title, slug, or numeric AMC movie ID.")],
    start_date: Annotated[
        str | None,
        typer.Option("--start", "--start-date", "--date", "-s", help="Start date (YYYY-MM-DD, today, tomorrow)."),
    ] = None,
    end_date: Annotated[
        str | None,
        typer.Option("--end", "--end-date", "-e", help="End date (YYYY-MM-DD, today, tomorrow)."),
    ] = None,
    days: Annotated[
        int | None,
        typer.Option("--days", help="Number of inclusive calendar days from start date (1-14)."),
    ] = None,
    days_of_week: Annotated[
        list[str] | None,
        typer.Option("--dow", "--days-of-week", help="Allowed NY weekdays (0-6 or mon..sun)."),
    ] = None,
    time_window: Annotated[
        str | None,
        typer.Option("--window", "--time-window", help="NY time window START-END (e.g. 18:00-22:30)."),
    ] = None,
    boroughs: Annotated[
        list[str] | None,
        typer.Option("--borough", "-b", help="Filter by NYC borough (repeatable or comma-separated)."),
    ] = None,
    theaters: Annotated[
        list[str] | None,
        typer.Option("--theater", "-t", help="Filter by theater slug or name (repeatable/CSV)."),
    ] = None,
    formats: Annotated[
        list[str] | None,
        typer.Option("--format", "-f", help="Desired format(s), e.g. imax, dolby, imax_laser."),
    ] = None,
    seating: Annotated[
        list[str] | None,
        typer.Option("--seating", help="Desired seating type(s): recliner, club_rocker, reserved."),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Require ALL requested formats & seating (STRICT_ALL)."),
    ] = False,
    filter_mode: Annotated[
        str | None,
        typer.Option("--filter-mode", help="Filter mode: ANY_MATCH or STRICT_ALL."),
    ] = None,
    party_size: Annotated[
        int,
        typer.Option("--party", "-p", min=1, help="Number of contiguous seats required."),
    ] = 1,
    min_score: Annotated[
        float,
        typer.Option("--min-score", "-m", min=0.0, max=100.0, help="Minimum sightline block score (0-100)."),
    ] = 75.0,
    include_accessible: Annotated[
        bool,
        typer.Option("--include-accessible", help="Allow wheelchair/companion seats in blocks."),
    ] = False,
    group_by: Annotated[
        str,
        typer.Option("--group-by", "-g", help="Output grouping: rank, date, or both."),
    ] = "rank",
    max_fetches: Annotated[
        int,
        typer.Option("--max-fetches", min=1, help="Max uncached Stage 3 seat-map fetches."),
    ] = 40,
    heatmap_limit: Annotated[
        int,
        typer.Option("--heatmap-limit", min=0, help="Number of top mini-heatmaps to render."),
    ] = 3,
    max_heatmap_cols: Annotated[
        int | None,
        typer.Option("--max-heatmap-cols", min=1, help="Optional adaptive column crop width."),
    ] = None,
    ascii_only: Annotated[
        bool,
        typer.Option("--ascii", help="Render ASCII mini-heatmaps instead of Unicode blocks."),
    ] = False,
    fresh: Annotated[
        bool,
        typer.Option("--fresh", help="Bypass Stage 3 seat-map cache."),
    ] = False,
    fresh_showtimes: Annotated[
        bool,
        typer.Option("--fresh-showtimes", help="Bypass Stage 2 showtimes cache."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output instead of Rich tables."),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress live progress spinner."),
    ] = False,
    headed: Annotated[
        bool,
        typer.Option("--headed", help="Run Playwright Chromium in headed mode for debugging."),
    ] = False,
) -> None:
    """Search NYC AMC theaters for a movie and rank showtimes by sightline + format."""
    console = _make_console()
    today_ny = datetime.now(NY_TZ).date()

    try:
        parsed_start = parse_date_arg(start_date, today_ny=today_ny) if start_date else today_ny
        if end_date is not None:
            parsed_end = parse_date_arg(end_date, today_ny=today_ny)
        elif days is not None:
            if days < 1 or days > 14:
                raise ValueError("--days must be between 1 and 14")
            from datetime import timedelta

            parsed_end = parsed_start + timedelta(days=days - 1)
        else:
            parsed_end = parsed_start

        parsed_dow = parse_dow_tokens(days_of_week)
        parsed_window = parse_time_window(time_window) if time_window else None
        parsed_boroughs = split_csv_tokens(boroughs) or None
        parsed_theaters = split_csv_tokens(theaters) or None
        parsed_formats = [parse_format_token(t) for t in split_csv_tokens(formats)]
        parsed_seating = [parse_seating_token(t) for t in split_csv_tokens(seating)]
        parsed_group = parse_group_by(group_by)

        resolved_mode: Literal["ANY_MATCH", "STRICT_ALL"]
        if strict:
            resolved_mode = "STRICT_ALL"
        elif filter_mode is not None:
            upper_mode = filter_mode.strip().upper()
            if upper_mode not in ("ANY_MATCH", "STRICT_ALL"):
                raise ValueError("--filter-mode must be ANY_MATCH or STRICT_ALL")
            resolved_mode = upper_mode  # type: ignore[assignment]
        else:
            resolved_mode = "ANY_MATCH"

        query = ShowtimeQuery(
            movie_query=movie,
            start_date=parsed_start,
            end_date=parsed_end,
            days_of_week=parsed_dow,
            time_window=parsed_window,
            boroughs=parsed_boroughs,
            theaters=parsed_theaters,
            formats=parsed_formats,
            seating=parsed_seating,
            filter_mode=resolved_mode,
            party_size=party_size,
            min_sightline_score=min_score,
            exclude_accessible=not include_accessible,
            group_by=parsed_group,
            max_seat_fetches=max_fetches,
        )
    except (ValueError, ValidationError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    settings = load_settings()
    if headed and settings.headless:
        settings = settings.model_copy(update={"headless": False})

    orch, cache, owns_cache = _build_orchestrator_and_cache(settings)

    async def _run() -> SearchProgressEvent:
        try:
            show_live = (not quiet) and (not json_output) and console.is_terminal
            return await _execute_search(
                orch,
                query,
                fresh=fresh,
                fresh_showtimes=fresh_showtimes,
                console=console,
                show_live=show_live,
            )
        finally:
            await orch.close()
            if owns_cache and cache is not None:
                cache.close()

    final_event = asyncio.run(_run())

    if json_output:
        typer.echo(final_event.model_dump_json(indent=2))
        return

    renderable = render_cli(
        final_event.results,
        final_event.diagnostic,
        query,
        group_by=query.group_by,
        min_score=query.min_sightline_score,
        heatmap_limit=heatmap_limit,
        max_heatmap_cols=max_heatmap_cols,
        unicode_blocks=not ascii_only,
    )
    console.print(renderable)
    short_hash = query.short_hash()
    console.print(
        f"[dim]Snapshot: {short_hash}  "
        f"(zero-scrape follow-up: amc view {short_hash} --group-by date --min-score 65)[/dim]"
    )


@app.command("view")
def view_cmd(
    query_hash: Annotated[str, typer.Argument(help="Full or 12-char short query_hash from a previous search.")],
    min_score: Annotated[
        float | None,
        typer.Option("--min-score", "-m", min=0.0, max=100.0, help="Override min_sightline_score without scraping."),
    ] = None,
    group_by: Annotated[
        str | None,
        typer.Option("--group-by", "-g", help="Override grouping (rank, date, both) without scraping."),
    ] = None,
    heatmap_limit: Annotated[
        int,
        typer.Option("--heatmap-limit", min=0, help="Number of top mini-heatmaps to render."),
    ] = 3,
    max_heatmap_cols: Annotated[
        int | None,
        typer.Option("--max-heatmap-cols", min=1, help="Optional adaptive column crop width."),
    ] = None,
    ascii_only: Annotated[
        bool,
        typer.Option("--ascii", help="Render ASCII mini-heatmaps instead of Unicode blocks."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Re-score and re-group a cached QuerySnapshot with zero scraping or network calls."""
    console = _make_console()
    parsed_group: Literal["rank", "date", "both"] | None = None
    if group_by is not None:
        try:
            parsed_group = parse_group_by(group_by)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    settings = load_settings()
    orch, cache, owns_cache = _build_orchestrator_and_cache(settings)
    try:
        view = orch.get_cached_view(
            query_hash,
            min_sightline_score=min_score,
            group_by=parsed_group,
        )
    finally:
        if owns_cache and cache is not None:
            cache.close()

    if view is None:
        console.print(f"[red]Snapshot not found or expired:[/red] {query_hash}")
        raise typer.Exit(code=1)

    snapshot, results, diagnostic = view
    eff_group = parsed_group or snapshot.query.group_by
    eff_min = snapshot.query.min_sightline_score if min_score is None else float(min_score)

    if json_output:
        payload = {
            "query_hash": snapshot.query_hash,
            "query": snapshot.query.model_dump(mode="json"),
            "results": [r.model_dump(mode="json") for r in results],
            "diagnostic": diagnostic.model_dump(mode="json") if diagnostic else None,
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    renderable = render_cli(
        results,
        diagnostic,
        snapshot.query,
        group_by=eff_group,
        min_score=eff_min,
        heatmap_limit=heatmap_limit,
        max_heatmap_cols=max_heatmap_cols,
        unicode_blocks=not ascii_only,
    )
    console.print(renderable)


@app.command("theaters")
def theaters_cmd(
    borough: Annotated[
        list[str] | None,
        typer.Option("--borough", "-b", help="Filter by NYC borough."),
    ] = None,
    formats: Annotated[
        list[str] | None,
        typer.Option("--format", "-f", help="Filter by supported format."),
    ] = None,
    seating: Annotated[
        list[str] | None,
        typer.Option("--seating", help="Filter by seating type."),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Require ALL requested formats & seating."),
    ] = False,
) -> None:
    """List the curated NYC AMC theater registry."""
    console = _make_console()
    settings = load_settings()
    registry = load_registry(settings.registry_path)

    try:
        parsed_formats = [parse_format_token(t) for t in split_csv_tokens(formats)]
        parsed_seating = [parse_seating_token(t) for t in split_csv_tokens(seating)]
        parsed_boroughs = split_csv_tokens(borough) or None
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    today_ny = datetime.now(NY_TZ).date()
    filter_q = ShowtimeQuery(
        movie_query="*",
        start_date=today_ny,
        end_date=today_ny,
        boroughs=parsed_boroughs,
        formats=parsed_formats,
        seating=parsed_seating,
        filter_mode="STRICT_ALL" if strict else "ANY_MATCH",
    )
    matched = filter_theaters_for_query(registry, filter_q)

    table = Table(title=f"NYC AMC Theaters ({len(matched)} matching)")
    table.add_column("Slug", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Borough")
    table.add_column("Formats")
    table.add_column("Seating")
    for t in matched:
        table.add_row(
            t.slug,
            t.name,
            t.borough,
            ", ".join(f.value for f in t.formats),
            ", ".join(s.value for s in t.seating),
        )
    console.print(table)


@app.command("cache-purge")
def cache_purge_cmd() -> None:
    """Purge expired entries from the local SQLite TTL cache."""
    console = _make_console()
    settings = load_settings()
    cache = _call_factory(cache_store_factory, settings)
    owns_cache = cache_store_factory is _default_cache_store_factory
    try:
        removed = cache.purge_expired()
    finally:
        if owns_cache:
            cache.close()
    console.print(f"Purged {removed} expired cache entry/entries.")


@app.command("bot")
def bot_cmd(
    headed: Annotated[
        bool,
        typer.Option("--headed", help="Run Playwright Chromium in headed mode for debugging."),
    ] = False,
) -> None:
    """Start the private single-user Telegram bot (fail-closed if token/user ID missing)."""
    console = _make_console()
    settings = load_settings()
    if headed and settings.headless:
        settings = settings.model_copy(update={"headless": False})

    if not settings.telegram_bot_token or settings.allowed_telegram_user_id is None:
        console.print(
            "[red]Missing TELEGRAM_BOT_TOKEN or ALLOWED_TELEGRAM_USER_ID in settings.[/red]"
        )
        raise typer.Exit(code=1)

    console.print(
        f"Starting private NYC AMC Telegram bot for user ID {settings.allowed_telegram_user_id}..."
    )
    run_telegram_bot(settings)


__all__ = [
    "app",
    "cache_store_factory",
    "load_settings",
    "orchestrator_factory",
    "seatmap_fetcher_factory",
    "showtime_provider_factory",
    "stream_seat_maps",
]
