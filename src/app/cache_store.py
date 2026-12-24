"""CloudStorage-safe SQLite TTL cache store for showtimes, seat maps, and query snapshots."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from src.models.schemas import QuerySnapshot, SeatMapPayload, ShowtimeCandidate

SHOWTIMES_TTL_SECONDS: float = 1800.0  # 30 minutes
SEATMAPS_TTL_SECONDS: float = 180.0  # 3 minutes
SNAPSHOTS_TTL_SECONDS: float = 600.0  # 10 minutes

_SHOWTIME_LIST_ADAPTER: TypeAdapter[list[ShowtimeCandidate]] = TypeAdapter(list[ShowtimeCandidate])


def _is_memory_db_target(db_path: Path | str) -> bool:
    raw = str(db_path).strip()
    return raw == ":memory:" or raw.startswith("file::memory:") or "mode=memory" in raw


def _normalize_slug(theater_slug: str) -> str:
    cleaned = theater_slug.strip().casefold()
    if not cleaned:
        raise ValueError("theater_slug must not be empty")
    return cleaned


def _normalize_date_ny(date_ny: date | str) -> str:
    if isinstance(date_ny, datetime):
        return date_ny.date().isoformat()
    if isinstance(date_ny, date):
        return date_ny.isoformat()
    raw = str(date_ny).strip()
    if not raw:
        raise ValueError("date_ny must not be empty")
    return date.fromisoformat(raw).isoformat()


def _normalize_showtime_id(showtime_id: str) -> str:
    cleaned = str(showtime_id).strip()
    if not cleaned:
        raise ValueError("showtime_id must not be empty")
    return cleaned


def _normalize_query_hash(query_hash: str) -> str:
    cleaned = str(query_hash).strip().lower()
    if not cleaned:
        raise ValueError("query_hash must not be empty")
    return cleaned


class CacheStore:
    """Thread-safe SQLite TTL cache with CloudStorage-safe DELETE journal pragmas."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        clock_fn: Callable[[], float] = time.time,
        showtimes_ttl_seconds: float = SHOWTIMES_TTL_SECONDS,
        seatmaps_ttl_seconds: float = SEATMAPS_TTL_SECONDS,
        snapshot_ttl_seconds: float = SNAPSHOTS_TTL_SECONDS,
    ) -> None:
        self._clock_fn = clock_fn
        self._showtimes_ttl = float(showtimes_ttl_seconds)
        self._seatmaps_ttl = float(seatmaps_ttl_seconds)
        self._snapshot_ttl = float(snapshot_ttl_seconds)
        self._lock = threading.RLock()
        self._closed = False

        raw_str = str(db_path).strip()
        is_uri = raw_str.startswith("file:")
        if _is_memory_db_target(db_path):
            self._db_path: Path | str = raw_str
            conn_target = raw_str
        else:
            resolved = Path(db_path).expanduser().resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = resolved
            conn_target = str(resolved)

        self._conn = sqlite3.connect(
            conn_target,
            timeout=5.0,
            check_same_thread=False,
            uri=is_uri,
        )
        self._initialize_db()

    @property
    def db_path(self) -> Path | str:
        return self._db_path

    def _initialize_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=DELETE;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            with self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS showtimes_cache (
                        theater_slug TEXT NOT NULL,
                        date_ny TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        fetched_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        PRIMARY KEY (theater_slug, date_ny)
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS seatmaps_cache (
                        showtime_id TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        fetched_at REAL NOT NULL,
                        expires_at REAL NOT NULL
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS query_snapshots (
                        query_hash TEXT PRIMARY KEY,
                        short_hash TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL
                    );
                    """
                )
                self._conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_query_snapshots_short_hash
                    ON query_snapshots (short_hash);
                    """
                )

    def _ensure_open(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("CacheStore is closed")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> CacheStore:
        with self._lock:
            self._ensure_open()
            return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def get_showtimes(
        self,
        theater_slug: str,
        date_ny: date | str,
        *,
        fresh: bool = False,
    ) -> list[ShowtimeCandidate] | None:
        slug = _normalize_slug(theater_slug)
        date_key = _normalize_date_ny(date_ny)
        with self._lock:
            conn = self._ensure_open()
            if fresh:
                return None

            row = conn.execute(
                """
                SELECT payload_json, expires_at
                FROM showtimes_cache
                WHERE theater_slug = ? AND date_ny = ?;
                """,
                (slug, date_key),
            ).fetchone()
            if row is None:
                return None

            payload_json, expires_at = row
            now = float(self._clock_fn())
            if float(expires_at) <= now:
                with conn:
                    conn.execute(
                        "DELETE FROM showtimes_cache WHERE theater_slug = ? AND date_ny = ?;",
                        (slug, date_key),
                    )
                return None

            try:
                return _SHOWTIME_LIST_ADAPTER.validate_json(payload_json)
            except (ValidationError, ValueError):
                with conn:
                    conn.execute(
                        "DELETE FROM showtimes_cache WHERE theater_slug = ? AND date_ny = ?;",
                        (slug, date_key),
                    )
                return None

    def set_showtimes(
        self,
        theater_slug: str,
        date_ny: date | str,
        candidates: Sequence[ShowtimeCandidate],
        *,
        ttl_seconds: float | None = None,
    ) -> None:
        slug = _normalize_slug(theater_slug)
        date_key = _normalize_date_ny(date_ny)
        ttl = self._showtimes_ttl if ttl_seconds is None else float(ttl_seconds)
        now = float(self._clock_fn())
        expires_at = now + ttl
        payload_json = _SHOWTIME_LIST_ADAPTER.dump_json(list(candidates)).decode("utf-8")

        with self._lock:
            conn = self._ensure_open()
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO showtimes_cache
                        (theater_slug, date_ny, payload_json, fetched_at, expires_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (slug, date_key, payload_json, now, expires_at),
                )

    def get_seatmap(
        self,
        showtime_id: str,
        *,
        fresh: bool = False,
    ) -> SeatMapPayload | None:
        sid = _normalize_showtime_id(showtime_id)
        with self._lock:
            conn = self._ensure_open()
            if fresh:
                return None

            row = conn.execute(
                """
                SELECT payload_json, expires_at
                FROM seatmaps_cache
                WHERE showtime_id = ?;
                """,
                (sid,),
            ).fetchone()
            if row is None:
                return None

            payload_json, expires_at = row
            now = float(self._clock_fn())
            if float(expires_at) <= now:
                with conn:
                    conn.execute("DELETE FROM seatmaps_cache WHERE showtime_id = ?;", (sid,))
                return None

            try:
                return SeatMapPayload.model_validate_json(payload_json)
            except (ValidationError, ValueError):
                with conn:
                    conn.execute("DELETE FROM seatmaps_cache WHERE showtime_id = ?;", (sid,))
                return None

    def set_seatmap(
        self,
        showtime_id: str,
        payload: SeatMapPayload,
        *,
        ttl_seconds: float | None = None,
    ) -> None:
        sid = _normalize_showtime_id(showtime_id)
        ttl = self._seatmaps_ttl if ttl_seconds is None else float(ttl_seconds)
        now = float(self._clock_fn())
        expires_at = now + ttl
        payload_json = payload.model_dump_json()

        with self._lock:
            conn = self._ensure_open()
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO seatmaps_cache
                        (showtime_id, payload_json, fetched_at, expires_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (sid, payload_json, now, expires_at),
                )

    def get_snapshot(
        self,
        query_hash: str,
        *,
        fresh: bool = False,
    ) -> QuerySnapshot | None:
        q_hash = _normalize_query_hash(query_hash)
        with self._lock:
            conn = self._ensure_open()
            if fresh:
                return None

            row = conn.execute(
                """
                SELECT snapshot_json, expires_at
                FROM query_snapshots
                WHERE query_hash = ?;
                """,
                (q_hash,),
            ).fetchone()
            if row is None:
                return None

            snapshot_json, expires_at = row
            now = float(self._clock_fn())
            if float(expires_at) <= now:
                with conn:
                    conn.execute("DELETE FROM query_snapshots WHERE query_hash = ?;", (q_hash,))
                return None

            try:
                return QuerySnapshot.model_validate_json(snapshot_json)
            except (ValidationError, ValueError):
                with conn:
                    conn.execute("DELETE FROM query_snapshots WHERE query_hash = ?;", (q_hash,))
                return None

    def get_snapshot_by_short_hash(
        self,
        short_hash: str,
        *,
        raise_on_collision: bool = False,
    ) -> QuerySnapshot | None:
        prefix = str(short_hash).strip().lower()
        if not prefix:
            return None

        with self._lock:
            conn = self._ensure_open()
            if len(prefix) == 12:
                rows = conn.execute(
                    """
                    SELECT query_hash, snapshot_json, expires_at
                    FROM query_snapshots
                    WHERE short_hash = ?;
                    """,
                    (prefix,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT query_hash, snapshot_json, expires_at
                    FROM query_snapshots
                    WHERE substr(query_hash, 1, ?) = ?;
                    """,
                    (len(prefix), prefix),
                ).fetchall()

            if not rows:
                return None

            now = float(self._clock_fn())
            to_delete: list[str] = []
            active_snapshots: list[QuerySnapshot] = []
            for row_hash, snapshot_json, expires_at in rows:
                if float(expires_at) <= now:
                    to_delete.append(row_hash)
                    continue
                try:
                    snap = QuerySnapshot.model_validate_json(snapshot_json)
                    active_snapshots.append(snap)
                except (ValidationError, ValueError):
                    to_delete.append(row_hash)

            if to_delete:
                with conn:
                    conn.executemany(
                        "DELETE FROM query_snapshots WHERE query_hash = ?;",
                        [(h,) for h in to_delete],
                    )

            if not active_snapshots:
                return None
            if len(active_snapshots) > 1:
                if raise_on_collision:
                    raise ValueError(
                        f"Ambiguous short_hash '{prefix}' matched {len(active_snapshots)} active snapshots"
                    )
                return None
            return active_snapshots[0]

    def set_snapshot(
        self,
        snapshot: QuerySnapshot,
        *,
        ttl_seconds: float | None = None,
    ) -> QuerySnapshot:
        q_hash = _normalize_query_hash(snapshot.query_hash)
        ttl = self._snapshot_ttl if ttl_seconds is None else float(ttl_seconds)
        now = float(self._clock_fn())
        expires_at = now + ttl
        stored = snapshot.model_copy(
            update={
                "query_hash": q_hash,
                "created_at": now,
                "expires_at": expires_at,
            }
        )
        short_hash = q_hash[:12]
        snapshot_json = stored.model_dump_json()

        with self._lock:
            conn = self._ensure_open()
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO query_snapshots
                        (query_hash, short_hash, snapshot_json, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (q_hash, short_hash, snapshot_json, now, expires_at),
                )
        return stored

    def purge_expired(self) -> int:
        now = float(self._clock_fn())
        deleted = 0
        with self._lock:
            conn = self._ensure_open()
            with conn:
                for table in ("showtimes_cache", "seatmaps_cache", "query_snapshots"):
                    cur = conn.execute(f"DELETE FROM {table} WHERE expires_at <= ?;", (now,))
                    if cur.rowcount and cur.rowcount > 0:
                        deleted += cur.rowcount
        return deleted


__all__ = [
    "CacheStore",
    "SEATMAPS_TTL_SECONDS",
    "SHOWTIMES_TTL_SECONDS",
    "SNAPSHOTS_TTL_SECONDS",
]
