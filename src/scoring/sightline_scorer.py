"""Pure deterministic geometric sightline scorer for 2D seat matrices."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.discovery.registry import resolve_sightline_params
from src.models.schemas import FormatEnum, NYCRegistry, SeatCell, SeatMatrix, SeatStatus, SightlineParams


def score_cell(
    r: int,
    c: int,
    rows: int,
    cols: int,
    params: SightlineParams,
) -> float:
    """Compute geometric sightline score S(r, c) clamped to [0.0, 100.0]."""
    r_norm = 0.5 if rows <= 1 else r / (rows - 1)
    c_norm = 0.5 if cols <= 1 else c / (cols - 1)

    gaussian = 100.0 * math.exp(
        -(((r_norm - params.r_star) ** 2) / (2.0 * (params.sigma_r ** 2)))
        - (((c_norm - params.c_star) ** 2) / (2.0 * (params.sigma_c ** 2)))
    )
    front_penalty = params.lambda_front * (max(0.0, params.r_min - r_norm) ** 2)
    return max(0.0, min(100.0, gaussian - front_penalty))


def score_matrix(matrix: SeatMatrix, params: SightlineParams) -> SeatMatrix:
    """Return a non-mutating copy of matrix with cell.score populated on non-gap seats."""
    rows = matrix.rows if matrix.rows > 0 else len(matrix.grid)
    cols = matrix.cols if matrix.cols > 0 else (len(matrix.grid[0]) if matrix.grid else 0)

    new_grid: list[list[SeatCell | None]] = []
    for r_idx, row in enumerate(matrix.grid):
        new_row: list[SeatCell | None] = []
        for c_idx, cell in enumerate(row):
            if cell is None:
                new_row.append(None)
            elif cell.status == SeatStatus.AISLE_GAP:
                new_row.append(cell.model_copy(update={"score": None}))
            else:
                cell_score = score_cell(r_idx, c_idx, rows, cols, params)
                new_row.append(cell.model_copy(update={"score": cell_score}))
        new_grid.append(new_row)

    return matrix.model_copy(update={"grid": new_grid})


def score_matrix_for_showtime(
    matrix: SeatMatrix,
    theater_slug: str,
    formats: Sequence[FormatEnum],
    registry: NYCRegistry,
) -> SeatMatrix:
    """Resolve room-specific sightline params and score the matrix without mutation."""
    params = resolve_sightline_params(theater_slug, formats, registry)
    return score_matrix(matrix, params)


__all__ = [
    "resolve_sightline_params",
    "score_cell",
    "score_matrix",
    "score_matrix_for_showtime",
]
