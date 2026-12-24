"""Offline unit tests for M4 CLI (Rich) and Telegram HTML presenter & mini-heatmaps."""

from __future__ import annotations

import json
import os
import socket
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.panel import Panel

from src.app import (
    Presenter,
    render_cli,
    render_cli_to_text,
    render_diagnostic,
    render_diagnostic_panel,
    render_mini_heatmap,
    render_progress,
    render_telegram_html,
    render_telegram_progress,
)
from src.discovery.registry import load_registry
from src.models.schemas import (
    EmptyResultDiagnostic,
    FormatEnum,
    NYCRegistry,
    RawSeat,
    ScoredBlock,
    ScoredShowtime,
    SearchProgressEvent,
    SeatCell,
    SeatMapPayload,
    SeatMatrix,
    SeatStatus,
    SeatingEnum,
    SeatingLayout,
    ShowtimeCandidate,
    ShowtimeQuery,
)
from src.scoring import (
    build_seat_matrix,
    find_blocks,
    resolve_sightline_params,
    score_matrix,
    score_showtime,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
ALLOWED_TELEGRAM_TAGS = frozenset({"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre", "a"})


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    real_socket = socket.socket

    def _deny_inet(*args: Any, **kwargs: Any) -> Any:
        family = kwargs.get("family", args[0] if args else socket.AF_INET)
        if family == socket.AF_UNIX:
            return real_socket(*args, **kwargs)
        raise AssertionError("Network calls are strictly forbidden in offline presenter tests")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network calls are strictly forbidden in offline presenter tests")

    monkeypatch.setattr(socket, "socket", _deny_inet)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "request", _deny)


@pytest.fixture(scope="module")
def registry() -> NYCRegistry:
    return load_registry()


class _TelegramHTMLValidator(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in ALLOWED_TELEGRAM_TAGS, f"Disallowed Telegram HTML tag: <{tag}>"
        if tag == "a":
            hrefs = [v for k, v in attrs if k == "href" and v is not None]
            assert len(hrefs) == 1
            self.links.append(hrefs[0])
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack, f"Unexpected closing tag </{tag}>"
        top = self.stack.pop()
        assert top == tag, f"Mismatched closing tag </{tag}> for <{top}>"

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raise AssertionError(f"Self-closing tag <{tag}/> not allowed in Telegram HTML")


def _assert_valid_telegram_html(chunks: list[str], *, max_len: int = 4096) -> list[str]:
    assert chunks
    all_links: list[str] = []
    for chunk in chunks:
        assert 1 <= len(chunk) <= max_len
        parser = _TelegramHTMLValidator()
        parser.feed(chunk)
        parser.close()
        assert not parser.stack, f"Unclosed tags in chunk: {parser.stack}"
        all_links.extend(parser.links)
    return all_links


def _load_and_score_fixture(
    filename: str,
    registry: NYCRegistry,
    *,
    fallback_slug: str,
    theater_name: str,
    formats: list[FormatEnum],
    seating: list[SeatingEnum],
    starts_at_utc: datetime,
    party_size: int = 2,
    movie_title: str = "Dune: Part Two",
) -> ScoredShowtime:
    path = FIXTURES_DIR / filename
    if not path.exists():
        if os.getenv("AMC_REQUIRE_REAL_FIXTURES") == "1":
            pytest.fail(f"Required M2 fixture missing: {path}")
        pytest.skip(f"Fixture {filename} not present")
    payload = SeatMapPayload.model_validate(json.loads(path.read_text(encoding="utf-8")))
    slug = payload.theatre_slug or fallback_slug
    matrix = build_seat_matrix(payload)
    params = resolve_sightline_params(slug, formats, registry)
    scored_matrix = score_matrix(matrix, params)
    blocks = find_blocks(scored_matrix, party_size=party_size, exclude_accessible=True, params=params)
    cand = ShowtimeCandidate(
        showtime_id=payload.showtime_id,
        movie_title=movie_title,
        movie_slug="dune-part-two",
        theater_slug=slug,
        theater_name=theater_name,
        borough="Manhattan",
        starts_at_utc=starts_at_utc,
        formats=formats,
        seating=seating,
        auditorium=payload.auditorium or "Auditorium 1",
    )
    scored = score_showtime(cand, scored_matrix, blocks, registry)
    assert scored is not None
    return scored


def _make_query(**overrides: Any) -> ShowtimeQuery:
    defaults: dict[str, Any] = {
        "movie_query": "Dune",
        "start_date": date(2026, 12, 1),
        "end_date": date(2026, 12, 2),
        "party_size": 2,
        "min_sightline_score": 75.0,
        "group_by": "rank",
    }
    defaults.update(overrides)
    return ShowtimeQuery(**defaults)


# ---------------------------------------------------------------------------
# Mini-Heatmap Tests (All 4 Real Fixtures + Styles + Edge Cases)
# ---------------------------------------------------------------------------


def test_mini_heatmap_all_four_real_fixtures(registry: NYCRegistry) -> None:
    s_imax = _load_and_score_fixture(
        "lincoln_square_imax.json",
        registry,
        fallback_slug="amc-lincoln-square-13",
        theater_name="AMC Lincoln Square 13",
        formats=[FormatEnum.IMAX_LASER],
        seating=[SeatingEnum.RESERVED],
        starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
    )
    # Full width (12x42): no I row, chosen seats marked with ★
    hm_imax_full = render_mini_heatmap(s_imax.matrix, s_imax.best_block, max_cols=None)
    assert "[SCREEN]" in hm_imax_full
    assert "★" in hm_imax_full
    assert " I " not in hm_imax_full
    assert "(cols " not in hm_imax_full

    # Adaptive mobile crop (max_cols=22) keeps chosen ★ block visible with clip marker
    hm_imax_crop = render_mini_heatmap(s_imax.matrix, s_imax.best_block, max_cols=22)
    assert "(cols " in hm_imax_crop
    assert "★" in hm_imax_crop
    row_lines = [ln for ln in hm_imax_crop.splitlines() if ln.strip().startswith("E")]
    assert len(row_lines) == 1
    assert row_lines[0].count("★") == 2

    # Split-level Dolby (16x28, split_level_rows=[4, 10, 11]) renders terrace dividers
    s_dolby = _load_and_score_fixture(
        "dolby_split_level.json",
        registry,
        fallback_slug="amc-lincoln-square-13",
        theater_name="AMC Lincoln Square 13",
        formats=[FormatEnum.DOLBY],
        seating=[SeatingEnum.RECLINER],
        starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
    )
    hm_dolby = render_mini_heatmap(s_dolby.matrix, s_dolby.best_block, max_cols=22)
    divider_lines = [ln for ln in hm_dolby.splitlines() if "───" in ln]
    assert len(divider_lines) == len(s_dolby.matrix.split_level_rows) == 3

    # Standard stadium Laser (14x11) fits unclipped under max_cols=22
    s_laser = _load_and_score_fixture(
        "standard_stadium_laser.json",
        registry,
        fallback_slug="amc-orpheum-7",
        theater_name="AMC Orpheum 7",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
        starts_at_utc=datetime(2026, 12, 2, 2, 0, tzinfo=timezone.utc),
    )
    hm_laser = render_mini_heatmap(s_laser.matrix, s_laser.best_block, max_cols=22)
    assert "(cols " not in hm_laser
    assert "★" in hm_laser and "□" in hm_laser and "×" in hm_laser

    # Small Recliner (9x18): unicode vs ascii vs emoji styles
    s_rec = _load_and_score_fixture(
        "small_recliner.json",
        registry,
        fallback_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
        starts_at_utc=datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc),
    )
    hm_uni = render_mini_heatmap(s_rec.matrix, s_rec.best_block, unicode_blocks=True)
    hm_ascii = render_mini_heatmap(s_rec.matrix, s_rec.best_block, unicode_blocks=False)
    hm_emoji = render_mini_heatmap(s_rec.matrix, s_rec.best_block, style="emoji")

    assert "★" in hm_uni and "■" in hm_uni
    assert "*" in hm_ascii and "#" in hm_ascii and "x" in hm_ascii and ">=" in hm_ascii
    assert "🟦" in hm_emoji and "🟩" in hm_emoji


def test_mini_heatmap_edge_cases_and_accessible_precedence() -> None:
    empty = SeatMatrix(showtime_id="empty", rows=0, cols=0)
    assert render_mini_heatmap(empty, None) == "[Empty seat map]"

    # Chosen accessible seat must still render ★ / * (precedence over taken symbol)
    grid = [
        [
            SeatCell(
                row_idx=0,
                col_idx=0,
                row_label="A",
                seat_label="A2",
                status=SeatStatus.WHEELCHAIR,
                seat_type="Wheelchair",
                is_accessible=True,
                score=90.0,
            ),
            SeatCell(
                row_idx=0,
                col_idx=1,
                row_label="A",
                seat_label="A1",
                status=SeatStatus.AVAILABLE,
                seat_type="CanReserve",
                is_accessible=False,
                score=70.0,
            ),
        ]
    ]
    mat = SeatMatrix(
        showtime_id="ada-1",
        rows=1,
        cols=2,
        row_labels=["A"],
        grid=grid,
        available_count=1,
        total_reservable_count=2,
    )
    block = ScoredBlock(
        row_idx=0,
        row_label="A",
        start_col=0,
        end_col=0,
        seat_labels=["A2"],
        seat_scores=[90.0],
        block_score=90.0,
    )
    hm = render_mini_heatmap(mat, block, show_screen=False, show_legend=False)
    assert hm.strip() == "A ★□"

    with pytest.raises(ValueError, match="max_cols"):
        render_mini_heatmap(mat, block, max_cols=0)
    with pytest.raises(ValueError, match="Unsupported"):
        render_mini_heatmap(mat, block, style="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# CLI, Progress & Diagnostic Rendering
# ---------------------------------------------------------------------------


def test_cli_rendering_modes_ny_date_grouping_and_diagnostics(registry: NYCRegistry) -> None:
    # 2026-12-02T04:30:00Z -> 2026-12-01 23:30 EST; 2026-12-02T05:05:00Z -> 2026-12-02 00:05 EST
    s_dec1 = _load_and_score_fixture(
        "small_recliner.json",
        registry,
        fallback_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
        starts_at_utc=datetime(2026, 12, 2, 4, 30, tzinfo=timezone.utc),
    )
    s_dec2 = _load_and_score_fixture(
        "standard_stadium_laser.json",
        registry,
        fallback_slug="amc-orpheum-7",
        theater_name="AMC Orpheum 7",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
        starts_at_utc=datetime(2026, 12, 2, 5, 5, tzinfo=timezone.utc),
    )

    q = _make_query(min_sightline_score=65.0)
    txt_rank = render_cli_to_text([s_dec1, s_dec2], None, q, group_by="rank", width=160)
    assert "Global Sightline & Format Leaderboard" in txt_rank
    assert "AMC 84th Street 6" in txt_rank
    assert "AMC Orpheum 7" in txt_rank

    txt_date = render_cli_to_text([s_dec1, s_dec2], None, q, group_by="date", width=160)
    assert "2026-12-01 (Tuesday)" in txt_date
    assert "2026-12-02 (Wednesday)" in txt_date
    assert txt_date.index("2026-12-01") < txt_date.index("2026-12-02")

    txt_both = render_cli_to_text([s_dec1, s_dec2], None, q, group_by="both", width=160)
    assert "Global Sightline & Format Leaderboard" in txt_both
    assert "2026-12-01 (Tuesday)" in txt_both

    # Raising min_score above highest score synthesizes near-miss diagnostic panel
    panel = render_cli([s_dec1, s_dec2], None, q, min_score=95.0)
    assert isinstance(panel, Panel)
    txt_empty = render_cli_to_text([s_dec1, s_dec2], None, q, min_score=95.0, width=140)
    assert "Best Near-Miss" in txt_empty
    assert s_dec1.booking_url in txt_empty

    diag = EmptyResultDiagnostic(
        eliminated_at_stage="stage3",
        stage1_theaters_remaining=2,
        stage2_showtimes_found=4,
        stage2_after_filters=2,
        stage3_fetches_attempted=2,
        stage3_threshold_filtered=2,
        highest_near_miss_score=s_dec1.block_score,
        highest_near_miss=s_dec1,
        reason="Below threshold",
        suggestion="Lower min_sightline_score",
    )
    diag_txt = render_diagnostic(diag)
    assert "eliminated at stage3" in diag_txt
    assert s_dec1.booking_url in diag_txt
    assert isinstance(render_diagnostic_panel(diag), Panel)

    prog_panel = render_progress(
        SearchProgressEvent(
            stage="stage3",
            checked_count=2,
            total_to_check=4,
            matches_found=1,
            latest_match=s_dec1,
            message="Checking seat maps",
        )
    )
    assert isinstance(prog_panel, Panel)


# ---------------------------------------------------------------------------
# Telegram HTML Rendering, Escaping, Tag Balance & Chunking
# ---------------------------------------------------------------------------


def test_telegram_html_escaping_deep_links_and_view_toggle(registry: NYCRegistry) -> None:
    s_rec = _load_and_score_fixture(
        "small_recliner.json",
        registry,
        fallback_slug="amc-84th-street-6",
        theater_name='AMC <84th> & "Street" 6',
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
        starts_at_utc=datetime(2026, 12, 2, 4, 30, tzinfo=timezone.utc),
        movie_title='Dune <3 & "Sand"',
    )
    s_laser = _load_and_score_fixture(
        "standard_stadium_laser.json",
        registry,
        fallback_slug="amc-orpheum-7",
        theater_name="AMC Orpheum 7",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
        starts_at_utc=datetime(2026, 12, 2, 5, 5, tzinfo=timezone.utc),
    )

    q = _make_query(movie_query='<script>Dune</script> & "Part 2"', min_sightline_score=75.0)

    # At 75.0 only s_rec (~79.97) qualifies
    chunks_rank = render_telegram_html([s_rec, s_laser], None, q, view_mode="rank")
    links_rank = _assert_valid_telegram_html(chunks_rank)
    joined_rank = "\n".join(chunks_rank)
    assert "<script>" not in joined_rank
    assert "&lt;script&gt;Dune&lt;/script&gt;" in joined_rank
    assert "&lt;84th&gt; &amp; &quot;Street&quot;" in joined_rank
    assert f"https://www.amctheatres.com/showtimes/{s_rec.showtime.showtime_id}/seats" in links_rank
    assert f"https://www.amctheatres.com/showtimes/{s_laser.showtime.showtime_id}/seats" not in links_rank

    # Zero-scrape toggle: Lower Score (-10 -> 65.0) + view_mode="date" reveals s_laser & NY dates
    chunks_date = render_telegram_html(
        [s_rec, s_laser], None, q, view_mode="date", min_score=65.0
    )
    links_date = _assert_valid_telegram_html(chunks_date)
    joined_date = "\n".join(chunks_date)
    assert "2026-12-01" in joined_date
    assert "2026-12-02" in joined_date
    assert f"https://www.amctheatres.com/showtimes/{s_laser.showtime.showtime_id}/seats" in links_date

    # Both mode + Presenter facade parity
    chunks_both = Presenter.render_telegram_html(
        [s_rec, s_laser], None, q, view_mode="both", min_score=65.0
    )
    _assert_valid_telegram_html(chunks_both)
    assert "Global Rank" in "\n".join(chunks_both)
    assert "By Date" in "\n".join(chunks_both)

    # Raising min_score above all results renders escaped near-miss diagnostic
    chunks_empty = render_telegram_html([s_rec, s_laser], None, q, min_score=95.0)
    _assert_valid_telegram_html(chunks_empty)
    joined_empty = "\n".join(chunks_empty)
    assert "No Qualifying Showtimes" in joined_empty
    assert "Highest Near-Miss" in joined_empty


def test_telegram_html_pagination_and_oversized_item_fallback(registry: NYCRegistry) -> None:
    base = _load_and_score_fixture(
        "small_recliner.json",
        registry,
        fallback_slug="amc-84th-street-6",
        theater_name="AMC 84th Street 6",
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
        starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
    )

    many_items: list[ScoredShowtime] = []
    for idx in range(25):
        sid = f"9900{idx:02d}"
        cand = base.showtime.model_copy(
            update={
                "showtime_id": sid,
                "theater_name": f"AMC Venue {idx} " + ("X" * 40),
                "booking_url": f"https://www.amctheatres.com/showtimes/{sid}/seats",
            }
        )
        many_items.append(
            base.model_copy(
                update={
                    "showtime": cand,
                    "booking_url": cand.booking_url,
                    "composite_score": 90.0 - idx * 0.1,
                }
            )
        )

    q = _make_query(min_sightline_score=0.0, group_by="rank")
    chunks = render_telegram_html(many_items, None, q, max_message_len=4096)
    assert len(chunks) > 1
    _assert_valid_telegram_html(chunks, max_len=4096)

    # Force single-item fallback (dropping heatmap -> compact -> plain truncation)
    tiny_chunks = render_telegram_html([many_items[0]], None, q, max_message_len=140)
    _assert_valid_telegram_html(tiny_chunks, max_len=140)

    # Progress HTML escaping & size bound
    prog_html = render_telegram_progress(
        SearchProgressEvent(
            stage="stage3",
            checked_count=1,
            total_to_check=5,
            matches_found=1,
            latest_match=many_items[0],
            message="Checking <A&B>",
        )
    )
    _assert_valid_telegram_html([prog_html], max_len=4096)
    assert "&lt;A&amp;B&gt;" in prog_html
