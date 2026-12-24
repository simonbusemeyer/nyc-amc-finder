"""Pure deterministic sightline scoring, block finding, and ranking engine."""

from src.scoring.block_finder import find_blocks
from src.scoring.matrix_builder import build_seat_matrix
from src.scoring.ranker import rank_results, score_showtime
from src.scoring.sightline_scorer import (
    resolve_sightline_params,
    score_cell,
    score_matrix,
    score_matrix_for_showtime,
)

__all__ = [
    "build_seat_matrix",
    "find_blocks",
    "rank_results",
    "resolve_sightline_params",
    "score_cell",
    "score_matrix",
    "score_matrix_for_showtime",
    "score_showtime",
]
