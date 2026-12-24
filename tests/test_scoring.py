"""Offline unit & archetype integration tests for the M3 deterministic scoring engine."""

from __future__ import annotations

import ast
import builtins
import json
import math
import os
import random
import socket
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import pytest

from src.discovery.registry import load_registry
from src.models.schemas import (
    NY_TZ,
    FormatEnum,
    NYCRegistry,
    RawSeat,
    RawSeatType,
    ScoredBlock,
    ScoredShowtime,
    SeatCell,
    SeatMapPayload,
    SeatMatrix,
    SeatStatus,
    SeatingEnum,
    SeatingLayout,
    ShowtimeCandidate,
    ShowtimeQuery,
    SightlineParams,
)
from src.scoring import (
    build_seat_matrix,
    find_blocks,
    rank_results,
    resolve_sightline_params,
    score_cell,
    score_matrix,
    score_matrix_for_showtime,
    score_showtime,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORING_DIR = REPO_ROOT / "src" / "scoring"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"

FORBIDDEN_SCORING_IMPORTS = frozenset(
    {
        "aiohttp",
        "asyncio",
        "dotenv",
        "glob",
        "http",
        "httpx",
        "io",
        "os",
        "patchright",
        "pathlib",
        "playwright",
        "requests",
        "shutil",
        "socket",
        "sqlite3",
        "ssl",
        "subprocess",
        "tempfile",
        "urllib",
        "websockets",
    }
)
FORBIDDEN_CALL_NAMES = frozenset({"open", "exec", "eval"})


@pytest.fixture(scope="module")
def registry() -> NYCRegistry:
    return load_registry()


def _make_seat(
    row: int,
    column: int,
    name: str,
    seat_type: RawSeatType = "CanReserve",
    *,
    available: bool = True,
    should_display: bool = True,
    seat_tier: str = "Regular",
) -> RawSeat:
    return RawSeat(
        row=row,
        column=column,
        name=name,
        type=seat_type,
        available=available,
        shouldDisplay=should_display,
        seatTier=seat_tier,
    )


def _make_payload(
    seats: list[RawSeat],
    *,
    showtime_id: str = "1001",
    rows: int | None = None,
    columns: int | None = None,
    theatre_slug: str = "amc-orpheum-7",
    auditorium: str = "Auditorium 1",
    attributes: list[str] | None = None,
) -> SeatMapPayload:
    max_r = max((s.row for s in seats), default=0) + 1
    max_c = max((s.column for s in seats), default=0) + 1
    return SeatMapPayload(
        showtime_id=showtime_id,
        theatre_slug=theatre_slug,
        auditorium=auditorium,
        attributes=attributes or [],
        source="fixture",
        seatingLayout=SeatingLayout(
            rows=rows if rows is not None else max(1, max_r),
            columns=columns if columns is not None else max(1, max_c),
            seats=seats,
        ),
    )


def _make_candidate(
    showtime_id: str = "1001",
    *,
    theater_slug: str = "amc-orpheum-7",
    theater_name: str = "AMC Orpheum 7",
    borough: str = "Manhattan",
    formats: list[FormatEnum] | None = None,
    seating: list[SeatingEnum] | None = None,
    starts_at_nyc: datetime | None = None,
) -> ShowtimeCandidate:
    nyc_dt = starts_at_nyc or datetime(2026, 12, 1, 19, 30, tzinfo=NY_TZ)
    return ShowtimeCandidate(
        showtime_id=showtime_id,
        movie_title="Dune: Part Two",
        movie_slug="dune-part-two",
        theater_slug=theater_slug,
        theater_name=theater_name,
        borough=borough,
        starts_at_utc=nyc_dt.astimezone(timezone.utc),
        starts_at_nyc=nyc_dt,
        formats=formats if formats is not None else [FormatEnum.LASER],
        seating=seating if seating is not None else [SeatingEnum.RESERVED],
        auditorium="Auditorium 1",
    )


def _make_query(
    *,
    party_size: int = 2,
    min_sightline_score: float = 75.0,
    exclude_accessible: bool = True,
) -> ShowtimeQuery:
    return ShowtimeQuery(
        movie_query="Dune",
        start_date=date(2026, 12, 1),
        end_date=date(2026, 12, 3),
        party_size=party_size,
        min_sightline_score=min_sightline_score,
        exclude_accessible=exclude_accessible,
    )


def _make_grid_payload(
    row_labels: list[str],
    cols: int,
    *,
    one_based: bool = True,
    aisle_cols: set[int] | None = None,
    gap_rows: set[int] | None = None,
    sold_coords: set[tuple[int, int]] | None = None,
    theatre_slug: str = "amc-orpheum-7",
    showtime_id: str = "grid-1",
) -> SeatMapPayload:
    aisle_cols = aisle_cols or set()
    gap_rows = gap_rows or set()
    sold_coords = sold_coords or set()
    offset = 1 if one_based else 0
    seats: list[RawSeat] = []
    for r in range(len(row_labels)):
        for c in range(cols):
            if r in gap_rows or c in aisle_cols:
                seats.append(
                    _make_seat(
                        r + offset,
                        c + offset,
                        "",
                        "NotASeat",
                        available=False,
                        should_display=False,
                    )
                )
            else:
                seat_num = cols - c
                seats.append(
                    _make_seat(
                        r + offset,
                        c + offset,
                        f"{row_labels[r]}{seat_num}",
                        "CanReserve",
                        available=(r, c) not in sold_coords,
                        should_display=True,
                    )
                )
    return _make_payload(
        seats,
        showtime_id=showtime_id,
        rows=len(row_labels),
        columns=cols,
        theatre_slug=theatre_slug,
    )


def _coerce_fixture_to_payload(raw: dict[str, Any], fallback_slug: str) -> SeatMapPayload:
    if "showtime" in raw and isinstance(raw["showtime"], dict):
        st = raw["showtime"]
        theatre = st.get("theatre") or {}
        edges = (st.get("attributes") or {}).get("edges") or []
        attrs = [
            e["node"]["code"]
            for e in edges
            if isinstance(e, dict) and isinstance(e.get("node"), dict) and e["node"].get("code")
        ]
        normalized = {
            "showtime_id": str(st.get("showtimeId") or st.get("showtime_id") or "fixture"),
            "theatre_slug": theatre.get("slug") or fallback_slug,
            "theatre_name": theatre.get("name"),
            "auditorium": st.get("auditorium"),
            "attributes": attrs,
            "source": "fixture",
            "seatingLayout": st["seatingLayout"],
        }
        return SeatMapPayload.model_validate(normalized)
    return SeatMapPayload.model_validate({**raw, "source": raw.get("source", "fixture")})


# ---------------------------------------------------------------------------
# Part 1: Isolation & Determinism
# ---------------------------------------------------------------------------


class TestScoringIsolationAndDeterminism:
    def test_scoring_modules_have_no_network_or_io_imports(self) -> None:
        py_files = sorted(SCORING_DIR.glob("*.py"))
        expected = {
            "__init__.py",
            "block_finder.py",
            "matrix_builder.py",
            "ranker.py",
            "sightline_scorer.py",
        }
        assert {p.name for p in py_files} == expected

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".", 1)[0]
                        assert top_pkg not in FORBIDDEN_SCORING_IMPORTS, (
                            f"{py_file.name} imports forbidden module {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_pkg = node.module.split(".", 1)[0]
                    assert top_pkg not in FORBIDDEN_SCORING_IMPORTS, (
                        f"{py_file.name} imports from forbidden module {node.module}"
                    )
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    assert node.func.id not in FORBIDDEN_CALL_NAMES, (
                        f"{py_file.name} calls forbidden builtin {node.func.id}()"
                    )

    def test_scoring_pipeline_zero_network_and_disk_io_at_runtime(
        self,
        registry: NYCRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _forbid(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Network or disk I/O is forbidden inside src/scoring")

        monkeypatch.setattr(socket, "socket", _forbid)
        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(builtins, "open", _forbid)

        payload = _make_grid_payload(
            ["A", "B", "C", "D", "E", "F", "G", "H"],
            12,
            aisle_cols={5},
            theatre_slug="amc-lincoln-square-13",
            showtime_id="runtime-guard-1",
        )
        candidate = _make_candidate(
            showtime_id="runtime-guard-1",
            theater_slug="amc-lincoln-square-13",
            formats=[FormatEnum.IMAX_LASER],
        )
        query = _make_query(party_size=2, min_sightline_score=70.0)

        matrix = build_seat_matrix(payload)
        params = resolve_sightline_params(candidate.theater_slug, candidate.formats, registry)
        scored_matrix = score_matrix(matrix, params)
        blocks = find_blocks(scored_matrix, query.party_size, query.exclude_accessible, params=params)
        scored_show = score_showtime(candidate, scored_matrix, blocks, registry)
        assert scored_show is not None
        ranked, diagnostic = rank_results(
            [scored_show],
            query,
            {
                "stage1_theaters_remaining": 1,
                "stage2_showtimes_found": 1,
                "stage2_after_filters": 1,
                "stage3_fetches_attempted": 1,
            },
        )
        assert diagnostic is None
        assert len(ranked) == 1

    def test_scoring_pipeline_is_deterministic(self, registry: NYCRegistry) -> None:
        base_payload = _make_grid_payload(
            ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K"],
            14,
            aisle_cols={6},
            gap_rows={3},
            sold_coords={(6, 7)},
            theatre_slug="amc-lincoln-square-13",
            showtime_id="det-1",
        )
        # Add duplicate coordinate with lower priority to confirm order-invariant deduplication
        seats_with_dup = list(base_payload.seats) + [
            _make_seat(2, 2, "DUP", "NotASeat", available=False, should_display=False)
        ]
        payload1 = _make_payload(
            seats_with_dup,
            showtime_id="det-1",
            rows=10,
            columns=14,
            theatre_slug="amc-lincoln-square-13",
        )
        shuffled = list(seats_with_dup)
        random.Random(42).shuffle(shuffled)
        payload2 = _make_payload(
            shuffled,
            showtime_id="det-1",
            rows=10,
            columns=14,
            theatre_slug="amc-lincoln-square-13",
        )

        candidate = _make_candidate(
            showtime_id="det-1",
            theater_slug="amc-lincoln-square-13",
            formats=[FormatEnum.IMAX_LASER],
        )
        query_pass = _make_query(party_size=2, min_sightline_score=50.0)
        query_empty = _make_query(party_size=2, min_sightline_score=99.99)

        def _run(p: SeatMapPayload, q: ShowtimeQuery) -> tuple[Any, ...]:
            m = build_seat_matrix(p)
            sm = score_matrix_for_showtime(m, candidate.theater_slug, candidate.formats, registry)
            params = resolve_sightline_params(candidate.theater_slug, candidate.formats, registry)
            blks = find_blocks(sm, q.party_size, q.exclude_accessible, params=params)
            ss = score_showtime(candidate, sm, blks, registry)
            assert ss is not None
            res, diag = rank_results([ss], q, {"stage1_theaters_remaining": 1})
            return (
                m.model_dump(),
                [b.model_dump() for b in blks],
                ss.model_dump(),
                [r.model_dump() for r in res],
                diag.model_dump() if diag else None,
            )

        assert _run(payload1, query_pass) == _run(payload2, query_pass)
        assert _run(payload1, query_empty) == _run(payload2, query_empty)


# ---------------------------------------------------------------------------
# Part 2: Mathematical & Edge-Case Tests (16 core scenarios)
# ---------------------------------------------------------------------------


def test_score_cell_gaussian_symmetry_and_peak() -> None:
    params = SightlineParams()  # r_star=0.62, c_star=0.50
    for rows, cols in ((11, 21), (12, 20)):
        for r in range(rows):
            for c in range(cols // 2):
                left = score_cell(r, c, rows, cols, params)
                right = score_cell(r, cols - 1 - c, rows, cols, params)
                assert left == pytest.approx(right, abs=1e-12)

    # Exact peak at r_norm = 31/50 = 0.62, c_norm = 50/100 = 0.50
    peak = score_cell(31, 50, 51, 101, params)
    assert peak == pytest.approx(100.0, abs=1e-12)

    # Vertical Gaussian symmetry around r_star=0.62 when both depths >= r_min=0.25
    # r_norm = 0.42 (r=42) and r_norm = 0.82 (r=82) on rows=101
    low = score_cell(42, 50, 101, 101, params)
    high = score_cell(82, 50, 101, 101, params)
    assert low == pytest.approx(high, abs=1e-12)


def test_score_cell_and_matrix_single_row_single_col_safeguards() -> None:
    params = SightlineParams()
    expected_center = 100.0 * math.exp(-(((0.5 - 0.62) ** 2) / (2.0 * (0.22**2))))
    assert score_cell(0, 0, 1, 1, params) == pytest.approx(expected_center, abs=1e-12)
    assert score_cell(0, 2, 1, 5, params) == pytest.approx(expected_center, abs=1e-12)
    assert score_cell(2, 0, 5, 1, params) == pytest.approx(
        score_cell(2, 1, 5, 3, params), abs=1e-12
    )  # both at r_norm=0.5, c_norm=0.5 (c=1 of 3)

    # 1x1 matrix through full pipeline
    p1x1 = _make_payload([_make_seat(1, 1, "A1")])
    m1x1 = score_matrix(build_seat_matrix(p1x1), params)
    assert m1x1.rows == 1
    assert m1x1.cols == 1
    assert m1x1.grid[0][0] is not None
    assert m1x1.grid[0][0].score == pytest.approx(expected_center, abs=1e-12)

    # 0x0 matrix when payload contains only NotASeat
    p_empty = _make_payload(
        [_make_seat(1, 1, "", "NotASeat", available=False, should_display=False)]
    )
    m_empty = build_seat_matrix(p_empty)
    assert m_empty.rows == 0
    assert m_empty.cols == 0
    assert m_empty.grid == []
    assert m_empty.row_labels == []
    assert m_empty.split_level_rows == []
    assert find_blocks(score_matrix(m_empty, params), 1) == []


def test_front_row_penalty_and_clamping() -> None:
    default_params = SightlineParams()
    # On rows=5, r=1 gives r_norm = 0.25 == r_min -> penalty is 0.0
    at_rmin = score_cell(1, 2, 5, 5, default_params)
    expected_gaussian_at_rmin = 100.0 * math.exp(
        -(((0.25 - 0.62) ** 2) / (2.0 * (0.22**2)))
    )
    assert at_rmin == pytest.approx(expected_gaussian_at_rmin, abs=1e-12)

    # At r=0, r_norm=0.0 -> front penalty = 400 * 0.25^2 = 25.0; far corner clamps to 0.0
    assert score_cell(0, 0, 10, 10, default_params) == 0.0
    assert score_cell(0, 5, 11, 11, default_params) == 0.0

    # Mild penalty that stays positive before clamping: r_norm=0.10, c_norm=0.50
    # Gaussian ~ 100 * exp(-0.52^2/(2*0.22^2)) ~ 6.12; penalty = 400 * 0.15^2 = 9.0 -> clamped 0.0
    # With smaller lambda_front=10, stays strictly between 0 and 100
    mild_params = SightlineParams(lambda_front=10.0)
    mild_score = score_cell(1, 5, 11, 11, mild_params)
    assert 0.0 < mild_score < 100.0

    # Score never exceeds 100.0 and SeatCell validation passes for extreme corners
    for r in range(10):
        for c in range(10):
            val = score_cell(r, c, 10, 10, default_params)
            assert 0.0 <= val <= 100.0


def test_score_matrix_non_mutating_and_skips_gaps() -> None:
    seats = [
        _make_seat(0, 0, "A4", "CanReserve", available=True),
        _make_seat(0, 1, "A3", "CanReserve", available=False),
        _make_seat(0, 2, "", "NotASeat", available=False, should_display=False),
        # col 3 intentionally omitted -> None
        _make_seat(0, 4, "A1", "Wheelchair", available=True),
        _make_seat(1, 0, "B4", "Companion", available=True),
        _make_seat(1, 1, "B3", "CanReserve", available=True, should_display=False),
    ]
    base_matrix = build_seat_matrix(_make_payload(seats, rows=2, columns=5))
    scored = score_matrix(base_matrix, SightlineParams())

    # Original matrix & cells remain untouched
    for row in base_matrix.grid:
        for cell in row:
            if cell is not None:
                assert cell.score is None

    # Returned matrix preserves None, keeps AISLE_GAP score=None, and scores all real cells
    assert scored.grid[0][3] is None
    assert scored.grid[0][2] is not None
    assert scored.grid[0][2].status == SeatStatus.AISLE_GAP
    assert scored.grid[0][2].score is None

    for (r, c) in ((0, 0), (0, 1), (0, 4), (1, 0), (1, 1)):
        cell = scored.grid[r][c]
        assert cell is not None
        assert cell.score is not None
        assert 0.0 <= cell.score <= 100.0


def test_find_blocks_rejects_aisle_and_none_splits() -> None:
    seats = [
        # Row 0: NotASeat aisle at col 2
        _make_seat(1, 1, "A4", "CanReserve"),
        _make_seat(1, 2, "A3", "CanReserve"),
        _make_seat(1, 3, "", "NotASeat", available=False, should_display=False),
        _make_seat(1, 4, "A2", "CanReserve"),
        _make_seat(1, 5, "A1", "CanReserve"),
        # Row 1: sparse None gap at col 2 (omitted)
        _make_seat(2, 1, "B4", "CanReserve"),
        _make_seat(2, 2, "B3", "CanReserve"),
        _make_seat(2, 4, "B2", "CanReserve"),
        _make_seat(2, 5, "B1", "CanReserve"),
    ]
    scored = score_matrix(build_seat_matrix(_make_payload(seats)), SightlineParams())

    blocks_p2 = find_blocks(scored, party_size=2)
    seat_groups = {tuple(b.seat_labels) for b in blocks_p2}
    assert seat_groups == {("A4", "A3"), ("A2", "A1"), ("B4", "B3"), ("B2", "B1")}
    assert ("A3", "A2") not in seat_groups
    assert ("B3", "B2") not in seat_groups

    assert find_blocks(scored, party_size=3) == []
    assert len(find_blocks(scored, party_size=1)) == 8


def test_accessible_seat_exclusion_and_sold_ada_safety() -> None:
    seats = [
        _make_seat(1, 1, "A5", "CanReserve", available=True, should_display=True),
        _make_seat(1, 2, "A4", "Wheelchair", available=True, should_display=True),
        _make_seat(1, 3, "A3", "Companion", available=True, should_display=True),
        _make_seat(1, 4, "A2", "Wheelchair", available=False, should_display=True),
        _make_seat(1, 5, "A1", "CanReserve", available=True, should_display=False),
    ]
    matrix = build_seat_matrix(_make_payload(seats))
    assert matrix.available_count == 1
    assert matrix.total_reservable_count == 1

    row = matrix.grid[0]
    assert [c.status for c in row if c is not None] == [
        SeatStatus.AVAILABLE,
        SeatStatus.WHEELCHAIR,
        SeatStatus.COMPANION,
        SeatStatus.SOLD,
        SeatStatus.UNAVAILABLE,
    ]
    assert row[1] is not None and row[1].is_accessible is True
    assert row[2] is not None and row[2].is_accessible is True
    assert row[3] is not None and row[3].is_accessible is True
    assert row[4] is not None and row[4].is_accessible is False

    scored = score_matrix(matrix, SightlineParams())

    # exclude_accessible=True: only A5 is eligible
    b_excl_1 = find_blocks(scored, party_size=1, exclude_accessible=True)
    assert [b.seat_labels for b in b_excl_1] == [["A5"]]
    assert find_blocks(scored, party_size=2, exclude_accessible=True) == []

    # exclude_accessible=False: A5, A4 (Wheelchair), A3 (Companion) are eligible; sold A2 & hidden A1 remain rejected
    b_incl_1 = find_blocks(scored, party_size=1, exclude_accessible=False)
    assert {tuple(b.seat_labels) for b in b_incl_1} == {("A5",), ("A4",), ("A3",)}
    b_incl_2 = find_blocks(scored, party_size=2, exclude_accessible=False)
    assert {tuple(b.seat_labels) for b in b_incl_2} == {("A5", "A4"), ("A4", "A3")}


def test_loveseat_independent_availability() -> None:
    seats_both_open = [
        _make_seat(1, 1, "J22", "LoveSeatLeft", available=True),
        _make_seat(1, 2, "J21", "LoveSeatRight", available=True),
    ]
    m_open = score_matrix(build_seat_matrix(_make_payload(seats_both_open)), SightlineParams())
    assert m_open.available_count == 2
    assert m_open.total_reservable_count == 2
    assert m_open.grid[0][0] is not None and m_open.grid[0][0].seat_type == "LoveSeatLeft"
    assert m_open.grid[0][1] is not None and m_open.grid[0][1].seat_type == "LoveSeatRight"
    assert [b.seat_labels for b in find_blocks(m_open, 2)] == [["J22", "J21"]]

    seats_half_sold = [
        _make_seat(1, 1, "J22", "LoveSeatLeft", available=False),
        _make_seat(1, 2, "J21", "LoveSeatRight", available=True),
    ]
    m_half = score_matrix(build_seat_matrix(_make_payload(seats_half_sold)), SightlineParams())
    assert m_half.available_count == 1
    assert m_half.total_reservable_count == 2
    assert m_half.grid[0][0] is not None and m_half.grid[0][0].status == SeatStatus.SOLD
    assert m_half.grid[0][1] is not None and m_half.grid[0][1].status == SeatStatus.AVAILABLE
    assert [b.seat_labels for b in find_blocks(m_half, 1)] == [["J21"]]
    assert find_blocks(m_half, 2) == []


def test_skipped_row_i_preservation() -> None:
    labels = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M"]
    m_one_based = build_seat_matrix(_make_grid_payload(labels, 6, one_based=True))
    m_zero_based = build_seat_matrix(_make_grid_payload(labels, 6, one_based=False))

    assert m_one_based.row_labels == labels
    assert "I" not in m_one_based.row_labels
    assert m_one_based.row_labels[8] == "J"
    assert m_one_based.model_dump() == m_zero_based.model_dump()


def test_split_level_gap_rows_and_outer_trim() -> None:
    # Build 18x10 raw grid where row 0 and row 17 (1-based: 1 and 18) and col 0 and col 9 are outer blank margins,
    # and internal rows 5 and 11, 12 (relative to active start row 2 -> indices 4, 10, 11) are all NotASeat.
    active_labels = ["A", "B", "C", "D", "", "E", "F", "G", "H", "J", "", "", "K", "L", "M", "N"]
    seats: list[RawSeat] = []
    # Outer top/bottom blank rows (row=1 and row=18) and outer cols (col=1 and col=10)
    for r_raw in range(1, 19):
        for c_raw in range(1, 11):
            if r_raw in (1, 18) or c_raw in (1, 10):
                seats.append(
                    _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                )
            else:
                rel_r = r_raw - 2
                label = active_labels[rel_r]
                if not label:
                    seats.append(
                        _make_seat(
                            r_raw, c_raw, "", "NotASeat", available=False, should_display=False
                        )
                    )
                else:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{10 - c_raw}", "CanReserve"))

    payload = _make_payload(seats, rows=18, columns=10, theatre_slug="amc-lincoln-square-13")
    matrix = build_seat_matrix(payload)
    assert matrix.rows == 16
    assert matrix.cols == 8
    assert matrix.split_level_rows == [4, 10, 11]
    assert matrix.row_labels[4] == ""
    assert matrix.row_labels[10] == ""
    assert matrix.row_labels[11] == ""
    assert matrix.row_labels[12] == "K"

    scored = score_matrix(matrix, SightlineParams())
    for gap_r in (4, 10, 11):
        for cell in scored.grid[gap_r]:
            assert cell is None or (cell.status == SeatStatus.AISLE_GAP and cell.score is None)

    blocks = find_blocks(scored, party_size=2)
    assert all(b.row_idx not in {4, 10, 11} for b in blocks)

    # Verify balcony row K (row_idx=12) keeps true r_norm = 12/15 = 0.80
    k_cell = scored.grid[12][3]
    assert k_cell is not None and k_cell.row_label == "K"
    assert k_cell.score == pytest.approx(score_cell(12, 3, 16, 8, SightlineParams()), abs=1e-12)


def test_right_to_left_seat_numbering_preserved() -> None:
    seats = [
        _make_seat(1, col, f"A{39 - col}", "CanReserve")
        for col in range(6, 39)  # column 6 -> A33 ... column 38 -> A1
    ]
    matrix = build_seat_matrix(_make_payload(seats, rows=1, columns=42))
    assert matrix.cols == 33
    assert matrix.grid[0][0] is not None and matrix.grid[0][0].seat_label == "A33"
    assert matrix.grid[0][-1] is not None and matrix.grid[0][-1].seat_label == "A1"

    scored = score_matrix(matrix, SightlineParams())
    best = find_blocks(scored, party_size=2)[0]
    # Center of 33 cols (0..32) is col 16 ("A17"); adjacent pair is ("A18", "A17") or ("A17", "A16")
    assert best.seat_labels in (["A18", "A17"], ["A17", "A16"])


def test_ragged_row_horizontal_centering() -> None:
    # Row A occupies cols 10..17 (8 seats), Row B occupies cols 2..25 (24 seats)
    seats: list[RawSeat] = []
    for c in range(10, 18):
        seats.append(_make_seat(1, c, f"A{18 - c}", "CanReserve"))
    for c in range(2, 26):
        seats.append(_make_seat(2, c, f"B{26 - c}", "CanReserve"))

    matrix = build_seat_matrix(_make_payload(seats, rows=2, columns=28))
    assert matrix.cols == 24
    # Row A must sit at col_idx 8..15, NOT left-aligned at 0..7
    for c_idx in range(8):
        assert matrix.grid[0][c_idx] is None
    for c_idx in range(8, 16):
        assert matrix.grid[0][c_idx] is not None
    for c_idx in range(16, 24):
        assert matrix.grid[0][c_idx] is None

    scored = score_matrix(matrix, SightlineParams(lambda_front=0.0))
    center_left = scored.grid[0][11]
    edge_left = scored.grid[0][8]
    assert center_left is not None and center_left.score is not None
    assert edge_left is not None and edge_left.score is not None
    assert center_left.score > edge_left.score


def test_lincoln_square_imax_depth_shift_and_override_inheritance(registry: NYCRegistry) -> None:
    p_imax_laser = resolve_sightline_params("amc-lincoln-square-13", [FormatEnum.IMAX_LASER], registry)
    p_imax_70 = resolve_sightline_params("amc-lincoln-square-13", [FormatEnum.IMAX_70MM], registry)
    p_imax = resolve_sightline_params("amc-lincoln-square-13", [FormatEnum.IMAX], registry)
    p_default = resolve_sightline_params("amc-orpheum-7", [FormatEnum.STANDARD], registry)

    assert p_imax_laser.r_star == pytest.approx(0.72)
    assert p_imax_70.r_star == pytest.approx(0.72)
    assert p_imax.r_star == pytest.approx(0.72)
    assert p_default.r_star == pytest.approx(0.62)

    # Verify IMAX -> IMAX_LASER override inheritance when explicit IMAX key is absent
    reg_copy = registry.model_copy(deep=True)
    lsq = reg_copy.get_theater("amc-lincoln-square-13")
    assert lsq is not None
    lsq.sightline_overrides.pop("IMAX", None)
    assert resolve_sightline_params("amc-lincoln-square-13", [FormatEnum.IMAX], reg_copy).r_star == pytest.approx(0.72)

    # 12-row IMAX-like auditorium: A..H, J..M (row_idx 7=H at 7/11=0.636, row_idx 8=J at 8/11=0.727)
    labels = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M"]
    matrix = build_seat_matrix(_make_grid_payload(labels, 11, one_based=True))

    best_default = find_blocks(score_matrix(matrix, p_default), party_size=2, params=p_default)[0]
    best_lsq = find_blocks(score_matrix(matrix, p_imax_laser), party_size=2, params=p_imax_laser)[0]
    assert best_default.row_label == "H"
    assert best_lsq.row_label == "J"


def test_block_spread_penalty_and_deterministic_tie_breaking() -> None:
    # (a) Equal-mean blocks: [80, 80] (score=80) beats [90, 70] (score=80 - 0.5*20 = 70)
    def _cell(r: int, c: int, label: str, sc: float) -> SeatCell:
        return SeatCell(
            row_idx=r,
            col_idx=c,
            row_label="A" if r == 0 else "B",
            seat_label=label,
            status=SeatStatus.AVAILABLE,
            seat_type="CanReserve",
            is_accessible=False,
            score=sc,
        )

    m_spread = SeatMatrix(
        showtime_id="spread-1",
        rows=2,
        cols=2,
        row_labels=["A", "B"],
        grid=[
            [_cell(0, 0, "A2", 90.0), _cell(0, 1, "A1", 70.0)],
            [_cell(1, 0, "B2", 80.0), _cell(1, 1, "B1", 80.0)],
        ],
        available_count=4,
        total_reservable_count=4,
        split_level_rows=[],
    )
    blocks_spread = find_blocks(m_spread, party_size=2)
    assert blocks_spread[0].seat_labels == ["B2", "B1"]
    assert blocks_spread[0].block_score == pytest.approx(80.0)
    assert blocks_spread[1].block_score == pytest.approx(70.0)

    # (b) Spread clamping to 0.0 when mean - 0.5*spread < 0
    m_clamp = SeatMatrix(
        showtime_id="clamp-1",
        rows=1,
        cols=2,
        row_labels=["A"],
        grid=[[_cell(0, 0, "A2", 10.0), _cell(0, 1, "A1", 40.0)]],  # mean=25, 0.5*30=15 -> 10
        available_count=2,
        total_reservable_count=2,
        split_level_rows=[],
    )
    assert find_blocks(m_clamp, party_size=2)[0].block_score == pytest.approx(10.0)
    m_clamp_3 = SeatMatrix(
        showtime_id="clamp-3",
        rows=1,
        cols=3,
        row_labels=["A"],
        grid=[[_cell(0, 0, "A3", 0.0), _cell(0, 1, "A2", 0.0), _cell(0, 2, "A1", 90.0)]],
        available_count=3,
        total_reservable_count=3,
        split_level_rows=[],
    )
    assert find_blocks(m_clamp_3, party_size=3)[0].block_score == 0.0

    # (c) Symmetric float tie on even-column grid (cols=10):
    # For party_size=1, cols 4 (4/9) and 5 (5/9) tie on block_score and distance to 0.5 -> start_col=4 wins
    m_sym = score_matrix(build_seat_matrix(_make_grid_payload(["A", "B", "C", "D"], 10)), SightlineParams())
    blocks_sym_1 = find_blocks(m_sym, party_size=1)
    assert blocks_sym_1[0].row_idx == 2
    assert blocks_sym_1[0].start_col == 4
    # For party_size=2 on cols=11, pairs (4,5) and (5,6) tie symmetrically around col 5 -> start_col=4 wins
    m_sym_11 = score_matrix(build_seat_matrix(_make_grid_payload(["A", "B", "C", "D"], 11)), SightlineParams())
    blocks_sym_2 = find_blocks(m_sym_11, party_size=2)
    assert blocks_sym_2[0].row_idx == 2
    assert blocks_sym_2[0].start_col == 4
    assert blocks_sym_2[0].end_col == 5


def test_find_blocks_validation_errors() -> None:
    unscored = build_seat_matrix(_make_grid_payload(["A", "B"], 4))
    scored = score_matrix(unscored, SightlineParams())

    with pytest.raises(ValueError, match="party_size"):
        find_blocks(scored, 0)
    with pytest.raises(ValueError, match="party_size"):
        find_blocks(scored, -2)
    with pytest.raises(ValueError, match="score=None"):
        find_blocks(unscored, 1)

    assert find_blocks(scored, 5) == []


def test_score_showtime_composite_formula_and_ranking(registry: NYCRegistry) -> None:
    # Empty blocks -> None
    m_zero = score_matrix(build_seat_matrix(_make_grid_payload(["A"], 2)), SightlineParams())
    cand = _make_candidate(showtime_id="empty-blks", formats=[FormatEnum.IMAX_70MM])
    assert score_showtime(cand, m_zero, [], registry) is None

    # Exact composite arithmetic across formats & scarcities
    def _build_scored_show(
        sid: str,
        fmt: FormatEnum,
        block_score: float,
        avail: int,
        total: int,
        starts_hour: int = 19,
    ) -> ScoredShowtime:
        cell = SeatCell(
            row_idx=0,
            col_idx=0,
            row_label="A",
            seat_label="A1",
            status=SeatStatus.AVAILABLE if avail > 0 else SeatStatus.WHEELCHAIR,
            seat_type="CanReserve" if avail > 0 else "Wheelchair",
            is_accessible=avail == 0 and total == 0,
            score=block_score,
        )
        mat = SeatMatrix(
            showtime_id=sid,
            rows=1,
            cols=1,
            row_labels=["A"],
            grid=[[cell]],
            available_count=avail,
            total_reservable_count=total,
            split_level_rows=[],
        )
        blk = ScoredBlock(
            row_idx=0,
            row_label="A",
            start_col=0,
            end_col=0,
            seat_labels=["A1"],
            seat_scores=[block_score],
            block_score=block_score,
        )
        c = _make_candidate(
            showtime_id=sid,
            formats=[fmt],
            starts_at_nyc=datetime(2026, 12, 1, starts_hour, 0, tzinfo=NY_TZ),
        )
        res = score_showtime(c, mat, [blk], registry)
        assert res is not None
        return res

    s_imax70 = _build_scored_show("imax70", FormatEnum.IMAX_70MM, 80.0, 5, 10)
    # 0.65*80 + 0.25*100 + 0.10*50 = 52 + 25 + 5 = 82.0
    assert s_imax70.format_bonus == pytest.approx(100.0)
    assert s_imax70.scarcity_score == pytest.approx(50.0)
    assert s_imax70.composite_score == pytest.approx(82.0)

    s_dolby = _build_scored_show("dolby", FormatEnum.DOLBY, 80.0, 0, 10)
    # 0.65*80 + 0.25*90 + 0.10*100 = 52 + 22.5 + 10 = 84.5
    assert s_dolby.scarcity_score == pytest.approx(100.0)
    assert s_dolby.composite_score == pytest.approx(84.5)

    s_std = _build_scored_show("std", FormatEnum.STANDARD, 80.0, 10, 10)
    # 0.65*80 + 0.25*40 + 0.10*0 = 52 + 10 + 0 = 62.0 (< 75, yet block_score=80 >= 75!)
    assert s_std.scarcity_score == pytest.approx(0.0)
    assert s_std.composite_score == pytest.approx(62.0)

    # Zero total_reservable_count guard -> scarcity_score = 0.0
    s_ada_only = _build_scored_show("ada", FormatEnum.IMAX_LASER, 70.0, 0, 0)
    assert s_ada_only.scarcity_score == pytest.approx(0.0)
    # 0.65*70 + 0.25*85 + 0 = 45.5 + 21.25 = 66.75
    assert s_ada_only.composite_score == pytest.approx(66.75)

    # Order-independent best_block selection when blocks list is unsorted
    low_blk = ScoredBlock(
        row_idx=0, row_label="A", start_col=0, end_col=0, seat_labels=["A2"], seat_scores=[60.0], block_score=60.0
    )
    high_blk = ScoredBlock(
        row_idx=0, row_label="A", start_col=1, end_col=1, seat_labels=["A1"], seat_scores=[92.0], block_score=92.0
    )
    ss_unsorted = score_showtime(cand, m_zero, [low_blk, high_blk], registry)
    assert ss_unsorted is not None
    assert ss_unsorted.best_block.seat_labels == ["A1"]
    assert ss_unsorted.block_score == pytest.approx(92.0)

    query = _make_query(party_size=1, min_sightline_score=75.0)
    ranked, diag = rank_results(
        [s_std, s_imax70, s_ada_only, s_dolby],
        query,
        {"stage1_theaters_remaining": 3, "stage2_showtimes_found": 4, "stage2_after_filters": 4},
    )
    assert diag is None
    # s_ada_only filtered out (block_score 70 < 75), s_std kept (block_score 80 >= 75), sorted desc by composite
    assert [r.showtime.showtime_id for r in ranked] == ["dolby", "imax70", "std"]


def test_rank_results_empty_diagnostic_all_stages(registry: NYCRegistry) -> None:
    query = _make_query(party_size=2, min_sightline_score=75.0)

    # Stage 1
    res1, diag1 = rank_results([], query, {"stage1_theaters_remaining": 0})
    assert res1 == [] and diag1 is not None
    assert diag1.eliminated_at_stage == "stage1"
    assert diag1.highest_near_miss is None
    assert diag1.reason and diag1.suggestion

    # Stage 2 no showtimes
    res2a, diag2a = rank_results(
        [],
        query,
        {"stage1_theaters_remaining": 4, "stage2_showtimes_found": 0, "stage2_after_filters": 0},
    )
    assert res2a == [] and diag2a is not None
    assert diag2a.eliminated_at_stage == "stage2"
    assert diag2a.stage1_theaters_remaining == 4

    # Stage 2 filtered out
    res2b, diag2b = rank_results(
        [],
        query,
        {"stage1_theaters_remaining": 4, "stage2_showtimes_found": 9, "stage2_after_filters": 0},
    )
    assert res2b == [] and diag2b is not None
    assert diag2b.eliminated_at_stage == "stage2"
    assert diag2b.stage2_showtimes_found == 9

    # Stage 3 no valid party blocks
    res3a, diag3a = rank_results(
        [],
        query,
        {
            "stage1_theaters_remaining": 4,
            "stage2_showtimes_found": 9,
            "stage2_after_filters": 3,
            "stage3_fetches_attempted": 3,
        },
    )
    assert res3a == [] and diag3a is not None
    assert diag3a.eliminated_at_stage == "stage3"
    assert diag3a.highest_near_miss is None
    assert diag3a.stage3_fetches_attempted == 3

    # Stage 3 near-miss threshold failure (both full stats and empty stats {})
    def _near_miss(sid: str, b_score: float) -> ScoredShowtime:
        cell = SeatCell(
            row_idx=0,
            col_idx=0,
            row_label="A",
            seat_label="A1",
            status=SeatStatus.AVAILABLE,
            seat_type="CanReserve",
            score=b_score,
        )
        mat = SeatMatrix(
            showtime_id=sid,
            rows=1,
            cols=1,
            row_labels=["A"],
            grid=[[cell]],
            available_count=1,
            total_reservable_count=1,
            split_level_rows=[],
        )
        blk = ScoredBlock(
            row_idx=0,
            row_label="A",
            start_col=0,
            end_col=0,
            seat_labels=["A1"],
            seat_scores=[b_score],
            block_score=b_score,
        )
        ss = score_showtime(_make_candidate(showtime_id=sid), mat, [blk], registry)
        assert ss is not None
        return ss

    nm_68 = _near_miss("nm-68", 68.0)
    nm_72 = _near_miss("nm-72", 72.0)

    for stats in (
        {},
        {
            "stage1_theaters_remaining": 2,
            "stage2_showtimes_found": 5,
            "stage2_after_filters": 2,
            "stage3_fetches_attempted": 2,
        },
    ):
        res3b, diag3b = rank_results([nm_68, nm_72], query, stats)
        assert res3b == [] and diag3b is not None
        assert diag3b.eliminated_at_stage == "stage3"
        assert diag3b.highest_near_miss_score == pytest.approx(72.0)
        assert diag3b.highest_near_miss is not None
        assert diag3b.highest_near_miss.showtime.showtime_id == "nm-72"
        assert diag3b.stage3_fetches_attempted >= 2
        assert "72" in diag3b.suggestion


def test_numeric_and_multiletter_row_label_fallbacks() -> None:
    seats = [
        _make_seat(0, 0, "AA2", "CanReserve"),
        _make_seat(0, 1, "AA1", "CanReserve"),
        _make_seat(1, 0, "2-10", "CanReserve"),
        _make_seat(2, 0, "101", "CanReserve"),
    ]
    matrix = build_seat_matrix(_make_payload(seats))
    assert matrix.row_labels == ["AA", "2", "R3"]


def test_coerce_fixture_supports_rsc_envelope() -> None:
    raw_rsc = {
        "showtime": {
            "showtimeId": 998877,
            "auditorium": "Auditorium 7",
            "theatre": {"slug": "amc-empire-25", "name": "AMC Empire 25"},
            "attributes": {"edges": [{"node": {"code": "dolbycinemaatamcprime"}}]},
            "seatingLayout": {
                "rows": 1,
                "columns": 2,
                "seats": [
                    {
                        "available": True,
                        "column": 1,
                        "row": 1,
                        "name": "A2",
                        "type": "CanReserve",
                        "seatTier": "Recliner",
                        "shouldDisplay": True,
                    },
                    {
                        "available": False,
                        "column": 2,
                        "row": 1,
                        "name": "A1",
                        "type": "CanReserve",
                        "seatTier": "Recliner",
                        "shouldDisplay": True,
                    },
                ],
            },
        }
    }
    payload = _coerce_fixture_to_payload(raw_rsc, "fallback-slug")
    assert payload.showtime_id == "998877"
    assert payload.theatre_slug == "amc-empire-25"
    assert payload.attributes == ["dolbycinemaatamcprime"]
    matrix = build_seat_matrix(payload)
    assert matrix.rows == 1 and matrix.cols == 2
    assert matrix.available_count == 1
    assert matrix.total_reservable_count == 2


# ---------------------------------------------------------------------------
# Part 3: Synthetic 4-Archetype Suite & Dual-Envelope Real Fixture Validation
# ---------------------------------------------------------------------------


def _build_archetype_payload(archetype: str) -> tuple[SeatMapPayload, ShowtimeCandidate]:
    if archetype == "lincoln_square_imax":
        labels = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M"]
        seats: list[RawSeat] = []
        for r_idx, label in enumerate(labels):
            r_raw = r_idx + 1
            for c_raw in range(6, 39):
                if r_idx < 2 and (c_raw < 10 or c_raw > 34):
                    continue
                if c_raw in (14, 30):
                    seats.append(
                        _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                    )
                elif r_idx == 8 and c_raw == 22:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{39 - c_raw}", "CanReserve", available=False))
                else:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{39 - c_raw}", "CanReserve", available=True))
        payload = _make_payload(
            seats,
            showtime_id="arch-imax",
            rows=12,
            columns=42,
            theatre_slug="amc-lincoln-square-13",
            auditorium="IMAX Theatre",
        )
        cand = _make_candidate(
            showtime_id="arch-imax",
            theater_slug="amc-lincoln-square-13",
            formats=[FormatEnum.IMAX_LASER],
            seating=[SeatingEnum.CLUB_ROCKER],
        )
        return payload, cand

    if archetype == "dolby_split_level":
        labels = ["A", "B", "C", "D", "", "E", "F", "G", "H", "J", "", "", "K", "L", "M", "N"]
        seats = []
        for r_idx, label in enumerate(labels):
            r_raw = r_idx + 1
            for c_raw in range(1, 29):
                if not label:
                    seats.append(
                        _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                    )
                elif r_idx == 15 and 10 <= c_raw <= 19:
                    seats.append(
                        _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                    )
                elif c_raw in (5, 24):
                    seats.append(
                        _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                    )
                elif label == "J" and c_raw == 12:
                    seats.append(_make_seat(r_raw, c_raw, "J17", "LoveSeatLeft", available=False))
                elif label == "J" and c_raw == 13:
                    seats.append(_make_seat(r_raw, c_raw, "J16", "LoveSeatRight", available=True))
                else:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{29 - c_raw}", "CanReserve"))
        payload = _make_payload(
            seats,
            showtime_id="arch-dolby",
            rows=16,
            columns=28,
            theatre_slug="amc-lincoln-square-13",
            auditorium="Dolby Cinema",
        )
        cand = _make_candidate(
            showtime_id="arch-dolby",
            theater_slug="amc-lincoln-square-13",
            formats=[FormatEnum.DOLBY],
            seating=[SeatingEnum.RECLINER],
        )
        return payload, cand

    if archetype == "standard_stadium_laser":
        labels = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M"]
        seats = []
        for r_idx, label in enumerate(labels):
            r_raw = r_idx + 1
            for c_raw in range(1, 25):
                if r_idx == 0 and (c_raw < 4 or c_raw > 21):
                    continue
                if c_raw in (7, 18):
                    seats.append(
                        _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                    )
                elif r_idx == 4 and c_raw == 10:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{25 - c_raw}", "Wheelchair", available=True))
                elif r_idx == 4 and c_raw == 11:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{25 - c_raw}", "Companion", available=True))
                else:
                    seats.append(_make_seat(r_raw, c_raw, f"{label}{25 - c_raw}", "CanReserve"))
        payload = _make_payload(
            seats,
            showtime_id="arch-laser",
            rows=12,
            columns=24,
            theatre_slug="amc-orpheum-7",
            auditorium="Auditorium 4",
        )
        cand = _make_candidate(
            showtime_id="arch-laser",
            theater_slug="amc-orpheum-7",
            formats=[FormatEnum.LASER],
            seating=[SeatingEnum.CLUB_ROCKER],
        )
        return payload, cand

    # small_recliner
    labels = ["A", "B", "C", "D", "E", "F", "G", "H", "J"]
    seats = []
    for r_idx, label in enumerate(labels):
        r_raw = r_idx + 1
        for c_raw in range(1, 19):
            if c_raw == 9:
                seats.append(
                    _make_seat(r_raw, c_raw, "", "NotASeat", available=False, should_display=False)
                )
            elif c_raw % 2 == 1:
                seats.append(_make_seat(r_raw, c_raw, f"{label}{19 - c_raw}", "LoveSeatLeft"))
            else:
                seats.append(_make_seat(r_raw, c_raw, f"{label}{19 - c_raw}", "LoveSeatRight"))
    payload = _make_payload(
        seats,
        showtime_id="arch-recliner",
        rows=9,
        columns=18,
        theatre_slug="amc-84th-street-6",
        auditorium="Auditorium 2",
    )
    cand = _make_candidate(
        showtime_id="arch-recliner",
        theater_slug="amc-84th-street-6",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    return payload, cand


@pytest.mark.parametrize(
    ("archetype", "expected_rows", "expected_r_star", "expected_split_rows"),
    [
        ("lincoln_square_imax", 12, 0.72, []),
        ("dolby_split_level", 16, 0.66, [4, 10, 11]),
        ("standard_stadium_laser", 12, 0.62, []),
        ("small_recliner", 9, 0.60, []),
    ],
)
def test_synthetic_four_archetypes_end_to_end(
    archetype: str,
    expected_rows: int,
    expected_r_star: float,
    expected_split_rows: list[int],
    registry: NYCRegistry,
) -> None:
    payload, cand = _build_archetype_payload(archetype)
    matrix = build_seat_matrix(payload)
    assert matrix.rows == expected_rows
    assert matrix.split_level_rows == expected_split_rows
    assert "I" not in matrix.row_labels

    params = resolve_sightline_params(cand.theater_slug, cand.formats, registry)
    assert params.r_star == pytest.approx(expected_r_star)

    scored_matrix = score_matrix(matrix, params)
    blocks = find_blocks(scored_matrix, party_size=2, exclude_accessible=True, params=params)
    assert blocks
    best = blocks[0]
    assert best.row_idx not in expected_split_rows
    for col in range(best.start_col, best.end_col + 1):
        cell = scored_matrix.grid[best.row_idx][col]
        assert cell is not None
        assert cell.status == SeatStatus.AVAILABLE
        assert not cell.is_accessible

    ss = score_showtime(cand, scored_matrix, blocks, registry)
    assert ss is not None
    assert 0.0 <= ss.composite_score <= 100.0
    ranked, diag = rank_results(
        [ss],
        _make_query(party_size=2, min_sightline_score=50.0),
        {"stage1_theaters_remaining": 1, "stage2_showtimes_found": 1, "stage2_after_filters": 1},
    )
    assert diag is None
    assert len(ranked) == 1


@pytest.mark.parametrize(
    ("filename", "fallback_slug", "formats"),
    [
        ("lincoln_square_imax.json", "amc-lincoln-square-13", [FormatEnum.IMAX_LASER]),
        ("dolby_split_level.json", "amc-lincoln-square-13", [FormatEnum.DOLBY]),
        ("standard_stadium_laser.json", "amc-orpheum-7", [FormatEnum.LASER]),
        ("small_recliner.json", "amc-84th-street-6", [FormatEnum.LASER]),
    ],
)
def test_real_fixtures_if_present(
    filename: str,
    fallback_slug: str,
    formats: list[FormatEnum],
    registry: NYCRegistry,
) -> None:
    fixture_path = FIXTURES_DIR / filename
    if not fixture_path.exists():
        if os.getenv("AMC_REQUIRE_REAL_FIXTURES") == "1":
            pytest.fail(f"Required M2 fixture missing: {fixture_path}")
        pytest.skip(f"M2 fixture {filename} not yet captured")

    raw_data = json.loads(fixture_path.read_text(encoding="utf-8"))
    payload = _coerce_fixture_to_payload(raw_data, fallback_slug)
    matrix = build_seat_matrix(payload)

    assert matrix.rows > 0
    assert matrix.cols > 0
    assert 0 <= matrix.available_count <= matrix.total_reservable_count

    slug = payload.theatre_slug or fallback_slug
    params = resolve_sightline_params(slug, formats, registry)
    scored_matrix = score_matrix(matrix, params)

    for row in scored_matrix.grid:
        for cell in row:
            if cell is None:
                continue
            if cell.status == SeatStatus.AISLE_GAP:
                assert cell.score is None
            else:
                assert cell.score is not None
                assert 0.0 <= cell.score <= 100.0

    cand = _make_candidate(
        showtime_id=payload.showtime_id,
        theater_slug=slug,
        formats=formats,
    )
    for party_size in (1, 2, 4):
        blocks = find_blocks(
            scored_matrix,
            party_size=party_size,
            exclude_accessible=True,
            params=params,
        )
        for block in blocks:
            assert block.end_col - block.start_col + 1 == party_size
            assert 0.0 <= block.block_score <= 100.0
            for c_idx in range(block.start_col, block.end_col + 1):
                cell = scored_matrix.grid[block.row_idx][c_idx]
                assert cell is not None
                assert cell.status == SeatStatus.AVAILABLE
                assert not cell.is_accessible

        ss = score_showtime(cand, scored_matrix, blocks, registry)
        if blocks:
            assert ss is not None
            assert 0.0 <= ss.composite_score <= 100.0
            assert ss.booking_url == f"https://www.amctheatres.com/showtimes/{payload.showtime_id}/seats"
            ranked, diag = rank_results(
                [ss],
                _make_query(party_size=party_size, min_sightline_score=0.0),
                {"stage1_theaters_remaining": 1, "stage2_showtimes_found": 1, "stage2_after_filters": 1},
            )
            assert diag is None
            assert len(ranked) == 1
        else:
            assert ss is None
