"""Shared CLI (Rich) and Telegram HTML presenter with compact monospace mini-heatmaps."""

from __future__ import annotations

import html
import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Literal

from rich import box
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.models.schemas import (
    NY_TZ,
    EmptyResultDiagnostic,
    ScoredBlock,
    ScoredShowtime,
    SeatMatrix,
    SeatStatus,
    ShowtimeQuery,
    SearchProgressEvent,
)

_PALETTES: dict[str, dict[str, str]] = {
    "unicode": {
        "chosen": "★",
        "sweet": "■",
        "fair": "□",
        "taken": "×",
        "gap": " ",
        "divider": "─",
        "left": "‹",
        "right": "›",
    },
    "ascii": {
        "chosen": "*",
        "sweet": "#",
        "fair": "o",
        "taken": "x",
        "gap": " ",
        "divider": "-",
        "left": "<",
        "right": ">",
    },
    "emoji": {
        "chosen": "🟦",
        "sweet": "🟩",
        "fair": "🟨",
        "taken": "⬛",
        "gap": "  ",
        "divider": "─",
        "left": "‹",
        "right": "›",
    },
}


def _rank_sort_key(item: ScoredShowtime) -> tuple[float, float, object, str]:
    return (
        -round(item.composite_score, 9),
        -round(item.block_score, 9),
        item.showtime.starts_at_nyc.astimezone(NY_TZ),
        item.showtime.showtime_id,
    )


def _date_item_sort_key(item: ScoredShowtime) -> tuple[object, float, str]:
    return (
        item.showtime.starts_at_nyc.astimezone(NY_TZ),
        -round(item.composite_score, 9),
        item.showtime.showtime_id,
    )


def _format_threshold(threshold: float) -> str:
    return str(int(threshold)) if float(threshold).is_integer() else f"{threshold:.1f}"


def _format_ny_time(item: ScoredShowtime) -> str:
    dt = item.showtime.starts_at_nyc.astimezone(NY_TZ)
    return dt.strftime("%a %b %d %I:%M %p %Z")


def _format_ny_clock(item: ScoredShowtime) -> str:
    dt = item.showtime.starts_at_nyc.astimezone(NY_TZ)
    return dt.strftime("%I:%M %p %Z")


def _format_tags(item: ScoredShowtime) -> str:
    fmts = [f.value for f in item.showtime.formats]
    seats = [s.value for s in item.showtime.seating]
    parts = fmts + seats
    return ", ".join(parts) if parts else "STANDARD"


def _synthesize_diagnostic(
    results: Sequence[ScoredShowtime],
    diagnostic: EmptyResultDiagnostic | None,
    query: ShowtimeQuery,
    threshold: float,
) -> EmptyResultDiagnostic:
    if results:
        near_miss = min(
            results,
            key=lambda s: (
                -round(s.block_score, 9),
                -round(s.composite_score, 9),
                s.showtime.starts_at_nyc,
                s.showtime.showtime_id,
            ),
        )
        near_score = near_miss.block_score
        suggested = max(0, math.floor(near_score))
        base_s1 = diagnostic.stage1_theaters_remaining if diagnostic else 0
        base_s2_found = diagnostic.stage2_showtimes_found if diagnostic else len(results)
        base_s2_filt = diagnostic.stage2_after_filters if diagnostic else len(results)
        base_s3_att = max(diagnostic.stage3_fetches_attempted if diagnostic else 0, len(results))
        return EmptyResultDiagnostic(
            eliminated_at_stage="stage3",
            stage1_theaters_remaining=base_s1,
            stage2_showtimes_found=base_s2_found,
            stage2_after_filters=base_s2_filt,
            stage3_fetches_attempted=base_s3_att,
            stage3_threshold_filtered=len(results),
            highest_near_miss_score=near_score,
            highest_near_miss=near_miss,
            reason=(
                f"{len(results)} showtime(s) had contiguous seating for party of {query.party_size}, "
                f"but none met min_sightline_score={threshold:.1f} "
                f"(highest near-miss: {near_score:.1f})."
            ),
            suggestion=(
                f"Lower min_sightline_score to {suggested} "
                "or relax format/time filters."
            ),
        )

    if diagnostic is not None:
        return diagnostic

    return EmptyResultDiagnostic(
        eliminated_at_stage="stage3",
        reason="No matching showtimes met all query filters.",
        suggestion="Broaden dates, theaters, formats, or lower min_sightline_score.",
    )


def render_mini_heatmap(
    matrix: SeatMatrix,
    best_block: ScoredBlock | None,
    *,
    unicode_blocks: bool = True,
    max_cols: int | None = None,
    sweet_spot_threshold: float = 75.0,
    style: Literal["unicode", "ascii", "emoji"] | None = None,
    show_screen: bool = True,
    show_legend: bool = True,
) -> str:
    """Render a compact front-to-back monospace mini-heatmap preserving physical left-to-right order."""
    if matrix.rows <= 0 or matrix.cols <= 0 or not matrix.grid:
        return "[Empty seat map]"

    resolved_style = style if style is not None else ("unicode" if unicode_blocks else "ascii")
    if resolved_style not in _PALETTES:
        raise ValueError(f"Unsupported heatmap style: {resolved_style!r}")
    palette = _PALETTES[resolved_style]

    total_cols = max(matrix.cols, max((len(row) for row in matrix.grid), default=0))
    if total_cols <= 0:
        return "[Empty seat map]"

    if max_cols is not None:
        if max_cols < 1:
            raise ValueError("max_cols must be >= 1")
        if total_cols > max_cols:
            center = (
                (best_block.start_col + best_block.end_col) // 2
                if best_block is not None
                else (total_cols // 2)
            )
            col_start = max(0, min(center - (max_cols // 2), total_cols - max_cols))
            col_end = col_start + max_cols
            if best_block is not None and (best_block.end_col - best_block.start_col + 1) <= max_cols:
                if best_block.start_col < col_start:
                    col_start = best_block.start_col
                    col_end = col_start + max_cols
                elif best_block.end_col >= col_end:
                    col_end = min(total_cols, best_block.end_col + 1)
                    col_start = max(0, col_end - max_cols)
        else:
            col_start, col_end = 0, total_cols
    else:
        col_start, col_end = 0, total_cols

    clipped_left = col_start > 0
    clipped_right = col_end < total_cols
    window_cols = col_end - col_start
    char_width = 2 if resolved_style == "emoji" else 1
    display_width = window_cols * char_width

    best_coords: set[tuple[int, int]] = set()
    if best_block is not None:
        best_coords = {
            (best_block.row_idx, c)
            for c in range(best_block.start_col, best_block.end_col + 1)
        }

    split_set = set(matrix.split_level_rows)
    lines: list[str] = []

    if show_screen:
        screen_label = "[SCREEN]"
        centered_screen = screen_label.center(max(display_width, len(screen_label)))
        clip_note = (
            f" (cols {col_start + 1}-{col_end}/{total_cols})"
            if (clipped_left or clipped_right)
            else ""
        )
        lines.append(f"   {centered_screen}{clip_note}")

    for r_idx in range(len(matrix.grid)):
        row = matrix.grid[r_idx]
        raw_label = matrix.row_labels[r_idx].strip() if r_idx < len(matrix.row_labels) else ""
        is_split = (r_idx in split_set) or (
            not raw_label
            and all(cell is None or cell.status == SeatStatus.AISLE_GAP for cell in row)
        )
        if is_split:
            lines.append("   " + (palette["divider"] * display_width))
            continue

        lbl = raw_label.rjust(2)
        left_marker = palette["left"] if clipped_left else " "
        right_marker = palette["right"] if clipped_right else ""
        row_tokens: list[str] = []
        for c_idx in range(col_start, col_end):
            if (r_idx, c_idx) in best_coords:
                row_tokens.append(palette["chosen"])
                continue
            cell = row[c_idx] if c_idx < len(row) else None
            if cell is None or cell.status == SeatStatus.AISLE_GAP:
                row_tokens.append(palette["gap"])
            elif cell.status == SeatStatus.AVAILABLE:
                if cell.score is not None and cell.score >= sweet_spot_threshold:
                    row_tokens.append(palette["sweet"])
                else:
                    row_tokens.append(palette["fair"])
            else:
                row_tokens.append(palette["taken"])
        lines.append(f"{lbl}{left_marker}{''.join(row_tokens)}{right_marker}")

    if show_legend:
        thresh_txt = _format_threshold(sweet_spot_threshold)
        ge_sym = ">=" if resolved_style == "ascii" else "≥"
        lines.append(
            f"{palette['chosen']} best  "
            f"{palette['sweet']} {ge_sym}{thresh_txt}  "
            f"{palette['fair']} <{thresh_txt}  "
            f"{palette['taken']} taken"
        )

    return "\n".join(lines)


def render_diagnostic(diagnostic: EmptyResultDiagnostic) -> str:
    """Render a plain-text EmptyResultDiagnostic summary."""
    lines = [
        f"No matching showtimes (eliminated at {diagnostic.eliminated_at_stage})",
        (
            "Funnel: "
            f"theaters={diagnostic.stage1_theaters_remaining}, "
            f"showtimes_found={diagnostic.stage2_showtimes_found}, "
            f"after_filters={diagnostic.stage2_after_filters}, "
            f"seatmaps_checked={diagnostic.stage3_fetches_attempted}, "
            f"threshold_filtered={diagnostic.stage3_threshold_filtered}"
        ),
        f"Reason: {diagnostic.reason}",
        f"Suggestion: {diagnostic.suggestion}",
    ]
    if diagnostic.highest_near_miss is not None:
        nm = diagnostic.highest_near_miss
        seats_str = ", ".join(nm.best_block.seat_labels)
        lines.append(
            f"Best near-miss: {nm.showtime.movie_title} @ {nm.showtime.theater_name} "
            f"({_format_ny_time(nm)}) — Seat {nm.block_score:.1f}, "
            f"Composite {nm.composite_score:.1f}, Seats [{seats_str}]"
        )
        lines.append(f"Booking URL: {nm.booking_url}")
    elif diagnostic.highest_near_miss_score is not None:
        lines.append(f"Highest near-miss score: {diagnostic.highest_near_miss_score:.1f}")
    return "\n".join(lines)


def render_diagnostic_panel(diagnostic: EmptyResultDiagnostic) -> Panel:
    """Render a Rich Panel for EmptyResultDiagnostic."""
    stage_color = {
        "stage1": "red",
        "stage2": "yellow",
        "stage3": "cyan",
    }.get(diagnostic.eliminated_at_stage.lower(), "yellow")

    body = Text()
    body.append(f"Stage: ", style="bold")
    body.append(f"{diagnostic.eliminated_at_stage}\n", style=f"bold {stage_color}")
    body.append(
        "Funnel: "
        f"theaters={diagnostic.stage1_theaters_remaining}, "
        f"showtimes={diagnostic.stage2_showtimes_found}, "
        f"filtered={diagnostic.stage2_after_filters}, "
        f"checked={diagnostic.stage3_fetches_attempted}, "
        f"threshold_filtered={diagnostic.stage3_threshold_filtered}\n",
        style="dim",
    )
    body.append("Reason: ", style="bold")
    body.append(f"{diagnostic.reason}\n")
    body.append("Suggestion: ", style="bold green")
    body.append(diagnostic.suggestion)

    if diagnostic.highest_near_miss is not None:
        nm = diagnostic.highest_near_miss
        seats_str = ", ".join(nm.best_block.seat_labels)
        body.append("\n\nBest Near-Miss: ", style="bold yellow")
        body.append(
            f"{nm.showtime.movie_title} @ {nm.showtime.theater_name} ({_format_ny_time(nm)})\n"
            f"Seat Score: {nm.block_score:.1f} | Composite: {nm.composite_score:.1f} | "
            f"Seats: {seats_str}\n"
            f"Link: {nm.booking_url}"
        )

    return Panel(
        body,
        title=f"[bold {stage_color}]No Qualifying Showtimes[/bold {stage_color}]",
        border_style=stage_color,
        expand=False,
    )


def render_progress(event: SearchProgressEvent) -> Panel:
    """Render a live Rich Panel for SearchProgressEvent."""
    body = Text()
    body.append("Stage: ", style="bold")
    body.append(f"{event.stage.upper()}\n", style="bold cyan")
    body.append(
        f"Checked: {event.checked_count}/{event.total_to_check}  |  "
        f"Matches: {event.matches_found}\n",
        style="bold",
    )
    if event.message:
        body.append(f"{event.message}\n")
    if event.latest_match is not None:
        lm = event.latest_match
        seats_str = ", ".join(lm.best_block.seat_labels)
        body.append("Latest Match: ", style="bold green")
        body.append(
            f"{lm.showtime.theater_name} ({_format_ny_time(lm)}) — "
            f"Seat {lm.block_score:.1f}, Seats [{seats_str}]"
        )
    return Panel(body, title="NYC AMC Showtime & Sightline Search", border_style="cyan", expand=False)


def _build_rank_table(ranked: Sequence[ScoredShowtime]) -> Table:
    table = Table(
        title="Global Sightline & Format Leaderboard",
        box=box.ROUNDED,
        show_lines=False,
        header_style="bold cyan",
    )
    table.add_column("#", justify="right", style="bold")
    table.add_column("Score (R / Seat)", justify="right")
    table.add_column("NY Time")
    table.add_column("Theater & Auditorium")
    table.add_column("Formats / Seating")
    table.add_column("Best Seats")
    table.add_column("Open", justify="right")
    table.add_column("Booking Link")

    for idx, item in enumerate(ranked, start=1):
        aud = f" ({item.showtime.auditorium})" if item.showtime.auditorium else ""
        table.add_row(
            str(idx),
            f"{item.composite_score:.1f} / {item.block_score:.1f}",
            _format_ny_time(item),
            f"{item.showtime.theater_name}{aud}",
            _format_tags(item),
            ", ".join(item.best_block.seat_labels),
            f"{item.available_count}/{item.total_reservable_count}",
            item.booking_url,
        )
    return table


def _build_date_tables(ranked: Sequence[ScoredShowtime]) -> list[Table]:
    by_date: dict[date, list[ScoredShowtime]] = defaultdict(list)
    for item in ranked:
        ny_date = item.showtime.starts_at_nyc.astimezone(NY_TZ).date()
        by_date[ny_date].append(item)

    tables: list[Table] = []
    for day in sorted(by_date):
        day_items = sorted(by_date[day], key=_date_item_sort_key)
        table = Table(
            title=f"{day.isoformat()} ({day.strftime('%A')})",
            box=box.ROUNDED,
            show_lines=False,
            header_style="bold magenta",
        )
        table.add_column("NY Time")
        table.add_column("Score (R / Seat)", justify="right")
        table.add_column("Theater & Auditorium")
        table.add_column("Formats / Seating")
        table.add_column("Best Seats")
        table.add_column("Open", justify="right")
        table.add_column("Booking Link")

        for item in day_items:
            aud = f" ({item.showtime.auditorium})" if item.showtime.auditorium else ""
            table.add_row(
                _format_ny_clock(item),
                f"{item.composite_score:.1f} / {item.block_score:.1f}",
                f"{item.showtime.theater_name}{aud}",
                _format_tags(item),
                ", ".join(item.best_block.seat_labels),
                f"{item.available_count}/{item.total_reservable_count}",
                item.booking_url,
            )
        tables.append(table)
    return tables


def render_cli(
    results: Sequence[ScoredShowtime],
    diagnostic: EmptyResultDiagnostic | None,
    query: ShowtimeQuery,
    *,
    group_by: Literal["rank", "date", "both"] | None = None,
    min_score: float | None = None,
    heatmap_limit: int = 3,
    max_heatmap_cols: int | None = None,
    unicode_blocks: bool = True,
) -> RenderableType:
    """Render ranked/date-grouped CLI results or EmptyResultDiagnostic as Rich renderables."""
    mode = group_by or query.group_by
    threshold = query.min_sightline_score if min_score is None else float(min_score)
    qualifying = [item for item in results if item.block_score >= threshold]

    if not qualifying:
        diag = _synthesize_diagnostic(results, diagnostic, query, threshold)
        return render_diagnostic_panel(diag)

    ranked = sorted(qualifying, key=_rank_sort_key)
    renderables: list[RenderableType] = []

    if mode in ("rank", "both"):
        renderables.append(_build_rank_table(ranked))
    if mode in ("date", "both"):
        renderables.extend(_build_date_tables(ranked))

    if heatmap_limit > 0:
        for idx, item in enumerate(ranked[:heatmap_limit], start=1):
            hm = render_mini_heatmap(
                item.matrix,
                item.best_block,
                unicode_blocks=unicode_blocks,
                max_cols=max_heatmap_cols,
                sweet_spot_threshold=threshold,
            )
            title = (
                f"#{idx} {item.showtime.theater_name} — {_format_ny_time(item)} "
                f"(Seats {', '.join(item.best_block.seat_labels)}, Seat {item.block_score:.1f})"
            )
            renderables.append(Panel(Text(hm), title=title, border_style="green", expand=False))

    return Group(*renderables)


def render_cli_to_text(
    results: Sequence[ScoredShowtime],
    diagnostic: EmptyResultDiagnostic | None,
    query: ShowtimeQuery,
    *,
    group_by: Literal["rank", "date", "both"] | None = None,
    min_score: float | None = None,
    heatmap_limit: int = 3,
    max_heatmap_cols: int | None = None,
    unicode_blocks: bool = True,
    width: int = 120,
) -> str:
    """Render CLI output to plain text via Rich Console recording."""
    renderable = render_cli(
        results,
        diagnostic,
        query,
        group_by=group_by,
        min_score=min_score,
        heatmap_limit=heatmap_limit,
        max_heatmap_cols=max_heatmap_cols,
        unicode_blocks=unicode_blocks,
    )
    console = Console(record=True, width=width, force_terminal=False, color_system=None)
    console.print(renderable)
    return console.export_text()


def _render_telegram_item_html(
    item: ScoredShowtime,
    *,
    rank_idx: int | None = None,
    include_heatmap: bool = False,
    threshold: float = 75.0,
    max_heatmap_cols: int = 22,
    unicode_blocks: bool = True,
    compact_text: bool = False,
    max_text_len: int | None = None,
) -> str:
    prefix = f"<b>#{rank_idx}</b> " if rank_idx is not None else ""
    theater_raw = item.showtime.theater_name
    aud_raw = f" ({item.showtime.auditorium})" if item.showtime.auditorium else ""
    movie_raw = item.showtime.movie_title
    seats_raw = ", ".join(item.best_block.seat_labels)
    tags_raw = _format_tags(item)
    ny_time_raw = _format_ny_time(item)
    url_raw = (
        item.booking_url
        or item.showtime.booking_url
        or f"https://www.amctheatres.com/showtimes/{item.showtime.showtime_id}/seats"
    )

    if max_text_len is not None:
        theater_raw = theater_raw[:max_text_len]
        movie_raw = movie_raw[:max_text_len]
        seats_raw = seats_raw[:max_text_len]
        aud_raw = aud_raw[:max_text_len]
        tags_raw = tags_raw[:max_text_len]

    esc_theater = html.escape(theater_raw, quote=True)
    esc_aud = html.escape(aud_raw, quote=True)
    esc_movie = html.escape(movie_raw, quote=True)
    esc_seats = html.escape(seats_raw, quote=True)
    esc_tags = html.escape(tags_raw, quote=True)
    esc_time = html.escape(ny_time_raw, quote=True)
    esc_url = html.escape(url_raw, quote=True)

    if compact_text:
        if max_text_len is None:
            return (
                f"{prefix}<b>{esc_theater}</b> — {esc_time}\n"
                f"<code>R {item.composite_score:.1f} | Seat {item.block_score:.1f}</code> • "
                f"{esc_tags} ({item.available_count}/{item.total_reservable_count} open) • "
                f"<a href=\"{esc_url}\">Book {esc_seats}</a>"
            )
        return (
            f"{prefix}<b>{esc_theater}</b> — {esc_time}\n"
            f"<code>R {item.composite_score:.1f} | Seat {item.block_score:.1f}</code> "
            f"<a href=\"{esc_url}\">Book {esc_seats}</a>"
        )

    lines = [
        f"{prefix}<b>{esc_theater}{esc_aud}</b>",
        f"<i>{esc_movie}</i> • {esc_time}",
        (
            f"Score: <code>R {item.composite_score:.1f}</code> "
            f"(Seat <code>{item.block_score:.1f}</code>) • {esc_tags}"
        ),
        (
            f"Seats: <code>{esc_seats}</code> "
            f"({item.available_count}/{item.total_reservable_count} open) • "
            f"<a href=\"{esc_url}\">🎟️ Book {esc_seats}</a>"
        ),
    ]
    if include_heatmap:
        hm = render_mini_heatmap(
            item.matrix,
            item.best_block,
            unicode_blocks=unicode_blocks,
            max_cols=max_heatmap_cols,
            sweet_spot_threshold=threshold,
        )
        lines.append(f"<pre>{html.escape(hm, quote=True)}</pre>")

    return "\n".join(lines)


def _fit_single_block_to_limit(block: str, max_message_len: int) -> str:
    if len(block) <= max_message_len:
        return block
    # Strip tags? Better: truncate plain text and re-escape cleanly if tags would break.
    import re

    plain = html.unescape(re.sub(r"<[^>]+>", "", block))
    if max_message_len <= 3:
        return html.escape(plain, quote=True)[:max_message_len]
    # Trim raw characters until escaped length <= max_message_len
    trimmed = plain[:max_message_len]
    while trimmed:
        candidate = html.escape(trimmed, quote=True)
        if len(candidate) <= max_message_len:
            return candidate
        trimmed = trimmed[:-1]
    return ""


def _pack_html_blocks(blocks: Sequence[str], max_message_len: int) -> list[str]:
    if max_message_len < 1:
        raise ValueError("max_message_len must be >= 1")
    chunks: list[str] = []
    current = ""
    for block in blocks:
        fitted = _fit_single_block_to_limit(block, max_message_len)
        if not fitted:
            continue
        if not current:
            current = fitted
        elif len(current) + 2 + len(fitted) <= max_message_len:
            current = f"{current}\n\n{fitted}"
        else:
            chunks.append(current)
            current = fitted
    if current:
        chunks.append(current)
    return chunks or [""]


def render_telegram_html(
    results: Sequence[ScoredShowtime],
    diagnostic: EmptyResultDiagnostic | None,
    query: ShowtimeQuery,
    *,
    view_mode: Literal["rank", "date", "both"] | None = None,
    min_score: float | None = None,
    heatmap_limit: int = 3,
    max_heatmap_cols: int = 22,
    max_message_len: int = 4096,
    unicode_blocks: bool = True,
    compact: bool = False,
) -> list[str]:
    """Render Telegram-safe HTML message chunks (<= max_message_len, balanced tags)."""
    if max_message_len < 1:
        raise ValueError("max_message_len must be >= 1")

    mode = view_mode or query.group_by
    threshold = query.min_sightline_score if min_score is None else float(min_score)
    qualifying = [item for item in results if item.block_score >= threshold]

    if not qualifying:
        diag = _synthesize_diagnostic(results, diagnostic, query, threshold)
        esc_movie = html.escape(query.movie_query, quote=True)
        esc_stage = html.escape(diag.eliminated_at_stage, quote=True)
        esc_reason = html.escape(diag.reason, quote=True)
        esc_sugg = html.escape(diag.suggestion, quote=True)
        blocks = [
            (
                f"🎬 <b>{esc_movie}</b> — <b>No Qualifying Showtimes</b>\n"
                f"Stage: <code>{esc_stage}</code>\n"
                f"Funnel: <code>theaters={diag.stage1_theaters_remaining}, "
                f"showtimes={diag.stage2_showtimes_found}, "
                f"filtered={diag.stage2_after_filters}, "
                f"checked={diag.stage3_fetches_attempted}, "
                f"threshold_filtered={diag.stage3_threshold_filtered}</code>\n"
                f"<b>Reason:</b> {esc_reason}\n"
                f"<b>Suggestion:</b> {esc_sugg}"
            )
        ]
        if diag.highest_near_miss is not None:
            nm = diag.highest_near_miss
            nm_block = _render_telegram_item_html(
                nm,
                include_heatmap=False,
                threshold=threshold,
                max_heatmap_cols=max_heatmap_cols,
                unicode_blocks=unicode_blocks,
            )
            blocks.append(f"🔎 <b>Highest Near-Miss</b>\n{nm_block}")
        return _pack_html_blocks(blocks, max_message_len)

    ranked = sorted(qualifying, key=_rank_sort_key)
    top_ids = {item.showtime.showtime_id for item in ranked[: max(0, heatmap_limit)]}

    esc_query = html.escape(query.movie_query, quote=True)
    header_block = (
        f"🎬 <b>{esc_query}</b> — <b>{len(ranked)}</b> match(es) "
        f"(Seat ≥ <code>{_format_threshold(threshold)}</code>, party <code>{query.party_size}</code>)"
    )

    def _safe_item_block(
        item: ScoredShowtime,
        *,
        rank_idx: int | None,
        with_heatmap: bool,
    ) -> str:
        full_block = _render_telegram_item_html(
            item,
            rank_idx=rank_idx,
            include_heatmap=with_heatmap,
            threshold=threshold,
            max_heatmap_cols=max_heatmap_cols,
            unicode_blocks=unicode_blocks,
            compact_text=compact and not with_heatmap,
        )
        if len(full_block) <= max_message_len:
            return full_block
        no_hm_block = _render_telegram_item_html(
            item,
            rank_idx=rank_idx,
            include_heatmap=False,
            threshold=threshold,
            max_heatmap_cols=max_heatmap_cols,
            unicode_blocks=unicode_blocks,
        )
        if len(no_hm_block) <= max_message_len:
            return no_hm_block
        compact_block = _render_telegram_item_html(
            item,
            rank_idx=rank_idx,
            include_heatmap=False,
            threshold=threshold,
            compact_text=True,
            max_text_len=max(12, max_message_len // 4),
        )
        if len(compact_block) <= max_message_len:
            return compact_block
        return _fit_single_block_to_limit(compact_block, max_message_len)

    blocks: list[str] = [header_block]

    if mode in ("rank", "both"):
        blocks.append("🏆 <b>Global Rank</b>")
        for idx, item in enumerate(ranked, start=1):
            blocks.append(
                _safe_item_block(
                    item,
                    rank_idx=idx,
                    with_heatmap=item.showtime.showtime_id in top_ids,
                )
            )

    if mode in ("date", "both"):
        if mode == "both":
            blocks.append("📅 <b>By Date (America/New_York)</b>")
        by_date: dict[date, list[ScoredShowtime]] = defaultdict(list)
        for item in ranked:
            by_date[item.showtime.starts_at_nyc.astimezone(NY_TZ).date()].append(item)
        for day in sorted(by_date):
            blocks.append(f"📅 <b>{day.isoformat()} ({day.strftime('%a')})</b>")
            for item in sorted(by_date[day], key=_date_item_sort_key):
                blocks.append(
                    _safe_item_block(
                        item,
                        rank_idx=None,
                        with_heatmap=(
                            mode == "date" and item.showtime.showtime_id in top_ids
                        ),
                    )
                )

    return _pack_html_blocks(blocks, max_message_len)


def render_telegram_progress(event: SearchProgressEvent) -> str:
    """Render a compact Telegram-safe HTML status message for live progress edits."""
    esc_stage = html.escape(event.stage.upper(), quote=True)
    esc_msg = html.escape(event.message or "Working...", quote=True)
    parts = [
        f"🔍 <b>Searching NYC AMC</b> (<code>{esc_stage}</code>)",
        f"Checked: <code>{event.checked_count}/{event.total_to_check}</code> • "
        f"Matches: <code>{event.matches_found}</code>",
        esc_msg,
    ]
    if event.latest_match is not None:
        lm = event.latest_match
        esc_theater = html.escape(lm.showtime.theater_name, quote=True)
        esc_time = html.escape(_format_ny_time(lm), quote=True)
        esc_seats = html.escape(", ".join(lm.best_block.seat_labels), quote=True)
        parts.append(
            f"Latest: <b>{esc_theater}</b> ({esc_time}) — "
            f"Seat <code>{lm.block_score:.1f}</code> [<code>{esc_seats}</code>]"
        )
    text = "\n".join(parts)
    if len(text) > 4096:
        return _fit_single_block_to_limit(text, 4096)
    return text


class Presenter:
    """Stateless facade exposing CLI and Telegram presentation helpers."""

    render_mini_heatmap = staticmethod(render_mini_heatmap)
    render_diagnostic = staticmethod(render_diagnostic)
    render_diagnostic_panel = staticmethod(render_diagnostic_panel)
    render_progress = staticmethod(render_progress)
    render_cli = staticmethod(render_cli)
    render_cli_to_text = staticmethod(render_cli_to_text)
    render_telegram_html = staticmethod(render_telegram_html)
    render_telegram_progress = staticmethod(render_telegram_progress)


__all__ = [
    "Presenter",
    "render_cli",
    "render_cli_to_text",
    "render_diagnostic",
    "render_diagnostic_panel",
    "render_mini_heatmap",
    "render_progress",
    "render_telegram_html",
    "render_telegram_progress",
]
