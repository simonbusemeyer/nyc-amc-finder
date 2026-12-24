"""Pure deterministic composite showtime ranker and empty-result diagnostic builder."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.models.schemas import (
    EmptyResultDiagnostic,
    NYCRegistry,
    ScoredBlock,
    ScoredShowtime,
    SeatMatrix,
    ShowtimeCandidate,
    ShowtimeQuery,
)
from src.scoring.block_finder import block_sort_key


def score_showtime(
    candidate: ShowtimeCandidate,
    matrix: SeatMatrix,
    blocks: list[ScoredBlock],
    registry: NYCRegistry,
) -> ScoredShowtime | None:
    """Compute composite showtime score R = 0.65*S_block + 0.25*F_bonus + 0.10*U_scarcity."""
    if not blocks:
        return None

    params = registry.resolve_sightline_params(candidate.theater_slug, candidate.formats)
    rows = matrix.rows if matrix.rows > 0 else len(matrix.grid)
    cols = matrix.cols if matrix.cols > 0 else (len(matrix.grid[0]) if matrix.grid else 0)
    best_block = min(
        blocks,
        key=lambda b: block_sort_key(b, rows, cols, target_c=params.c_star, target_r=params.r_star),
    )

    s_block = max(0.0, min(100.0, float(best_block.block_score)))
    f_bonus = max(0.0, min(100.0, float(registry.format_bonus_for(candidate.formats))))

    if matrix.total_reservable_count <= 0:
        u_scarcity = 0.0
    else:
        raw_scarcity = 100.0 * (1.0 - (matrix.available_count / matrix.total_reservable_count))
        u_scarcity = max(0.0, min(100.0, raw_scarcity))

    composite = max(0.0, min(100.0, 0.65 * s_block + 0.25 * f_bonus + 0.10 * u_scarcity))
    booking_url = (
        candidate.booking_url.strip()
        or f"https://www.amctheatres.com/showtimes/{candidate.showtime_id}/seats"
    )

    return ScoredShowtime(
        showtime=candidate,
        best_block=best_block,
        block_score=s_block,
        format_bonus=f_bonus,
        scarcity_score=u_scarcity,
        composite_score=composite,
        available_count=matrix.available_count,
        total_reservable_count=matrix.total_reservable_count,
        matrix=matrix,
        booking_url=booking_url,
    )


def rank_results(
    scored: Sequence[ScoredShowtime],
    query: ShowtimeQuery,
    funnel_stats: Mapping[str, int],
) -> tuple[list[ScoredShowtime], EmptyResultDiagnostic | None]:
    """Filter by min_sightline_score, rank descending by composite_score, or build diagnostic."""
    qualifying = [item for item in scored if item.block_score >= query.min_sightline_score]
    qualifying.sort(
        key=lambda s: (
            -round(s.composite_score, 9),
            -round(s.block_score, 9),
            s.showtime.starts_at_nyc,
            s.showtime.showtime_id,
        )
    )
    if qualifying:
        return qualifying, None

    s1_rem = max(0, int(funnel_stats.get("stage1_theaters_remaining", 0)))
    s2_found = max(0, int(funnel_stats.get("stage2_showtimes_found", 0)))
    s2_filt = max(0, int(funnel_stats.get("stage2_after_filters", 0)))
    s3_att = max(0, int(funnel_stats.get("stage3_fetches_attempted", 0)))
    s3_thresh = max(0, int(funnel_stats.get("stage3_threshold_filtered", 0)), len(scored))

    if scored:
        s3_att = max(s3_att, len(scored))
        highest_near_miss = min(
            scored,
            key=lambda s: (
                -round(s.block_score, 9),
                -round(s.composite_score, 9),
                s.showtime.starts_at_nyc,
                s.showtime.showtime_id,
            ),
        )
        near_miss_score = highest_near_miss.block_score
        suggested_threshold = max(0, math.floor(near_miss_score))
        diagnostic = EmptyResultDiagnostic(
            eliminated_at_stage="stage3",
            stage1_theaters_remaining=s1_rem,
            stage2_showtimes_found=s2_found,
            stage2_after_filters=s2_filt,
            stage3_fetches_attempted=s3_att,
            stage3_threshold_filtered=s3_thresh,
            highest_near_miss_score=near_miss_score,
            highest_near_miss=highest_near_miss,
            reason=(
                f"{len(scored)} showtime(s) had contiguous seating for party of {query.party_size}, "
                f"but none met min_sightline_score={query.min_sightline_score:.1f} "
                f"(highest near-miss: {near_miss_score:.1f})."
            ),
            suggestion=(
                f"Lower min_sightline_score to {suggested_threshold} "
                "or relax format/time filters."
            ),
        )
        return [], diagnostic

    if s1_rem == 0:
        diagnostic = EmptyResultDiagnostic(
            eliminated_at_stage="stage1",
            stage1_theaters_remaining=0,
            stage2_showtimes_found=s2_found,
            stage2_after_filters=s2_filt,
            stage3_fetches_attempted=s3_att,
            stage3_threshold_filtered=s3_thresh,
            highest_near_miss_score=None,
            highest_near_miss=None,
            reason="No NYC AMC theaters matched the requested borough, theater, format, or seating filters.",
            suggestion="Broaden boroughs, theaters, formats, or seating, or switch filter_mode to ANY_MATCH.",
        )
    elif s2_found == 0:
        diagnostic = EmptyResultDiagnostic(
            eliminated_at_stage="stage2",
            stage1_theaters_remaining=s1_rem,
            stage2_showtimes_found=0,
            stage2_after_filters=s2_filt,
            stage3_fetches_attempted=s3_att,
            stage3_threshold_filtered=s3_thresh,
            highest_near_miss_score=None,
            highest_near_miss=None,
            reason=(
                f"Found {s1_rem} matching theater(s), but no showtimes were scheduled "
                f"for '{query.movie_query}' in the requested date range."
            ),
            suggestion="Verify the movie title or expand start_date/end_date (up to 14 days).",
        )
    elif s2_filt == 0:
        diagnostic = EmptyResultDiagnostic(
            eliminated_at_stage="stage2",
            stage1_theaters_remaining=s1_rem,
            stage2_showtimes_found=s2_found,
            stage2_after_filters=0,
            stage3_fetches_attempted=s3_att,
            stage3_threshold_filtered=s3_thresh,
            highest_near_miss_score=None,
            highest_near_miss=None,
            reason=(
                f"Discovered {s2_found} showtime(s), but all were eliminated by "
                "days_of_week, time_window, format/seating, or sold-out filters."
            ),
            suggestion="Widen time_window, clear days_of_week restrictions, or switch filter_mode to ANY_MATCH.",
        )
    else:
        diagnostic = EmptyResultDiagnostic(
            eliminated_at_stage="stage3",
            stage1_theaters_remaining=s1_rem,
            stage2_showtimes_found=s2_found,
            stage2_after_filters=s2_filt,
            stage3_fetches_attempted=s3_att,
            stage3_threshold_filtered=s3_thresh,
            highest_near_miss_score=None,
            highest_near_miss=None,
            reason=(
                f"Checked {s3_att} showtime seat map(s), but none had "
                f"{query.party_size} contiguous available seat(s)."
            ),
            suggestion=(
                "Try a smaller party_size, allow accessible seats (exclude_accessible=False), "
                "or expand your date/time window."
            ),
        )

    return [], diagnostic
