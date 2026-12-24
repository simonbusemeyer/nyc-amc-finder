"""Pure deterministic 2D seat matrix builder from validated AMC SeatMapPayload."""

from __future__ import annotations

import re

from src.models.schemas import RawSeat, SeatCell, SeatMapPayload, SeatMatrix, SeatStatus

_ALPHA_ROW_RE = re.compile(r"^([A-Za-z]+)")
_NUMERIC_ROW_RE = re.compile(r"^(\d+)-")
_ACCESSIBLE_TYPES = frozenset({"Wheelchair", "Companion"})


def _seat_priority(seat: RawSeat) -> tuple[int, int, int, str, str, str]:
    """Deterministic coordinate deduplication priority key."""
    return (
        1 if seat.type != "NotASeat" else 0,
        1 if seat.should_display else 0,
        1 if not seat.available else 0,
        seat.type,
        seat.name,
        seat.seat_tier,
    )


def _extract_row_label(row_idx: int, active_row_seats: list[RawSeat]) -> str:
    """Extract row label from seat names in a row without inferring skipped letters."""
    ordered = sorted(
        active_row_seats,
        key=lambda s: (0 if s.should_display else 1, s.column, s.name),
    )
    for seat in ordered:
        name = seat.name.strip()
        if not name:
            continue
        alpha_match = _ALPHA_ROW_RE.match(name)
        if alpha_match:
            return alpha_match.group(1)
        numeric_match = _NUMERIC_ROW_RE.match(name)
        if numeric_match:
            return numeric_match.group(1)
    return f"R{row_idx + 1}"


def _map_seat_status(raw: RawSeat) -> tuple[SeatStatus, bool, str]:
    """Map RawSeat (type, should_display, available) to (SeatStatus, is_accessible, seat_label)."""
    if raw.type == "NotASeat":
        return SeatStatus.AISLE_GAP, False, ""

    seat_label = raw.name.strip()
    is_accessible = raw.type in _ACCESSIBLE_TYPES

    if is_accessible:
        if not raw.should_display:
            return SeatStatus.UNAVAILABLE, True, seat_label
        if not raw.available:
            return SeatStatus.SOLD, True, seat_label
        if raw.type == "Wheelchair":
            return SeatStatus.WHEELCHAIR, True, seat_label
        return SeatStatus.COMPANION, True, seat_label

    # Standard / Loveseat reservable types: CanReserve, LoveSeatLeft, LoveSeatRight
    if not raw.should_display:
        return SeatStatus.UNAVAILABLE, False, seat_label
    if raw.available:
        return SeatStatus.AVAILABLE, False, seat_label
    return SeatStatus.SOLD, False, seat_label


def build_seat_matrix(payload: SeatMapPayload) -> SeatMatrix:
    """Build a normalized 2D SeatMatrix preserving aisles, split-level gaps, and ragged alignment."""
    active_seats = [seat for seat in payload.seats if seat.type != "NotASeat"]
    if not active_seats:
        return SeatMatrix(
            showtime_id=payload.showtime_id,
            rows=0,
            cols=0,
            row_labels=[],
            grid=[],
            available_count=0,
            total_reservable_count=0,
            split_level_rows=[],
            auditorium=payload.auditorium,
        )

    min_row = min(seat.row for seat in active_seats)
    max_row = max(seat.row for seat in active_seats)
    min_col = min(seat.column for seat in active_seats)
    max_col = max(seat.column for seat in active_seats)

    rows = max_row - min_row + 1
    cols = max_col - min_col + 1

    deduped: dict[tuple[int, int], RawSeat] = {}
    for seat in payload.seats:
        if seat.row < min_row or seat.row > max_row or seat.column < min_col or seat.column > max_col:
            continue
        coord = (seat.row - min_row, seat.column - min_col)
        existing = deduped.get(coord)
        if existing is None or _seat_priority(seat) > _seat_priority(existing):
            deduped[coord] = seat

    active_by_row: dict[int, list[RawSeat]] = {r: [] for r in range(rows)}
    for (r_idx, _c_idx), seat in deduped.items():
        if seat.type != "NotASeat":
            active_by_row[r_idx].append(seat)

    row_labels: list[str] = []
    split_level_rows: list[int] = []
    for r_idx in range(rows):
        row_active = active_by_row[r_idx]
        if not row_active:
            split_level_rows.append(r_idx)
            row_labels.append("")
        else:
            row_labels.append(_extract_row_label(r_idx, row_active))

    grid: list[list[SeatCell | None]] = [[None for _ in range(cols)] for _ in range(rows)]
    available_count = 0
    total_reservable_count = 0

    for (r_idx, c_idx), raw in sorted(deduped.items()):
        status, is_accessible, seat_label = _map_seat_status(raw)
        seat_tier = raw.seat_tier.strip() or "Regular"
        cell = SeatCell(
            row_idx=r_idx,
            col_idx=c_idx,
            row_label=row_labels[r_idx],
            seat_label=seat_label,
            status=status,
            seat_type=raw.type,
            is_accessible=is_accessible,
            seat_tier=seat_tier,
            score=None,
        )
        grid[r_idx][c_idx] = cell

        if not is_accessible:
            if status == SeatStatus.AVAILABLE:
                available_count += 1
                total_reservable_count += 1
            elif status == SeatStatus.SOLD:
                total_reservable_count += 1

    return SeatMatrix(
        showtime_id=payload.showtime_id,
        rows=rows,
        cols=cols,
        row_labels=row_labels,
        grid=grid,
        available_count=available_count,
        total_reservable_count=total_reservable_count,
        split_level_rows=split_level_rows,
        auditorium=payload.auditorium,
    )
