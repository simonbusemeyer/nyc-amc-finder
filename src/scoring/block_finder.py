"""Pure deterministic contiguous party block finder."""

from __future__ import annotations

from src.models.schemas import ScoredBlock, SeatCell, SeatMatrix, SeatStatus, SightlineParams

_ELIGIBLE_WITH_ACCESSIBLE = frozenset(
    {SeatStatus.AVAILABLE, SeatStatus.WHEELCHAIR, SeatStatus.COMPANION}
)


def _row_norm(row_idx: int, rows: int) -> float:
    return 0.5 if rows <= 1 else row_idx / (rows - 1)


def _col_norm_mid(start_col: int, end_col: int, cols: int) -> float:
    return 0.5 if cols <= 1 else ((start_col + end_col) / 2.0) / (cols - 1)


def block_sort_key(
    block: ScoredBlock,
    rows: int,
    cols: int,
    *,
    target_c: float = 0.50,
    target_r: float = 0.62,
) -> tuple[float, float, float, int, int]:
    """Deterministic ranking key for ScoredBlock tie-breaking."""
    return (
        -round(block.block_score, 9),
        round(abs(_col_norm_mid(block.start_col, block.end_col, cols) - target_c), 9),
        round(abs(_row_norm(block.row_idx, rows) - target_r), 9),
        block.row_idx,
        block.start_col,
    )


def _is_window_eligible(window: list[SeatCell | None], exclude_accessible: bool) -> bool:
    for cell in window:
        if cell is None or cell.status == SeatStatus.AISLE_GAP:
            return False
        if exclude_accessible:
            if cell.is_accessible or cell.status != SeatStatus.AVAILABLE:
                return False
        else:
            if cell.status not in _ELIGIBLE_WITH_ACCESSIBLE:
                return False
    return True


def find_blocks(
    matrix: SeatMatrix,
    party_size: int,
    exclude_accessible: bool = True,
    *,
    params: SightlineParams | None = None,
) -> list[ScoredBlock]:
    """Find and sort all valid contiguous blocks of size party_size in matrix."""
    if party_size < 1:
        raise ValueError(f"party_size must be >= 1, got {party_size}")

    rows = matrix.rows if matrix.rows > 0 else len(matrix.grid)
    cols = matrix.cols if matrix.cols > 0 else (len(matrix.grid[0]) if matrix.grid else 0)
    if not matrix.grid or rows <= 0 or cols < party_size:
        return []

    blocks: list[ScoredBlock] = []
    for r_idx, row in enumerate(matrix.grid):
        if len(row) < party_size:
            continue
        for start_col in range(len(row) - party_size + 1):
            end_col = start_col + party_size - 1
            window = row[start_col : end_col + 1]
            if not _is_window_eligible(window, exclude_accessible):
                continue

            scores: list[float] = []
            labels: list[str] = []
            for cell in window:
                assert cell is not None
                if cell.score is None:
                    raise ValueError(
                        f"SeatCell at ({r_idx}, {cell.col_idx}) has score=None; call score_matrix() first"
                    )
                scores.append(float(cell.score))
                labels.append(cell.seat_label)

            mean_score = sum(scores) / len(scores)
            spread = max(scores) - min(scores)
            block_score = max(0.0, min(100.0, mean_score - 0.5 * spread))

            first_cell = window[0]
            assert first_cell is not None
            row_label = first_cell.row_label or (
                matrix.row_labels[r_idx] if r_idx < len(matrix.row_labels) else str(r_idx)
            )

            blocks.append(
                ScoredBlock(
                    row_idx=r_idx,
                    row_label=row_label,
                    start_col=start_col,
                    end_col=end_col,
                    seat_labels=labels,
                    seat_scores=scores,
                    block_score=block_score,
                )
            )

    target_c = params.c_star if params is not None else 0.50
    target_r = params.r_star if params is not None else 0.62
    blocks.sort(key=lambda b: block_sort_key(b, rows, cols, target_c=target_c, target_r=target_r))
    return blocks
