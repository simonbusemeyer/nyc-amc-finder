"""Application layer: SQLite TTL cache, 3-stage funnel orchestrator, and CLI/Telegram presenter."""

from __future__ import annotations

from src.app.cache_store import (
    SEATMAPS_TTL_SECONDS,
    SHOWTIMES_TTL_SECONDS,
    SNAPSHOTS_TTL_SECONDS,
    CacheStore,
)
from src.app.orchestrator import Orchestrator, rescore_from_snapshot
from src.app.presenter import (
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

__all__ = [
    "CacheStore",
    "Orchestrator",
    "Presenter",
    "SEATMAPS_TTL_SECONDS",
    "SHOWTIMES_TTL_SECONDS",
    "SNAPSHOTS_TTL_SECONDS",
    "render_cli",
    "render_cli_to_text",
    "render_diagnostic",
    "render_diagnostic_panel",
    "render_mini_heatmap",
    "render_progress",
    "render_telegram_html",
    "render_telegram_progress",
    "rescore_from_snapshot",
]
