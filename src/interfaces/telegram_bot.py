"""Private single-user Telegram Bot interface (python-telegram-bot v22+)."""

from __future__ import annotations

import asyncio
import contextlib
import html
import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import ValidationError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.app.cache_store import CacheStore
from src.app.orchestrator import Orchestrator
from src.app.presenter import render_telegram_html, render_telegram_progress
from src.config import Settings, load_settings
from src.discovery.registry import load_registry
from src.interfaces.query_parser import parse_bot_query_args
from src.models.schemas import NY_TZ, SearchProgressEvent, ShowtimeQuery

logger = logging.getLogger(__name__)

_MODE_TO_CHAR: dict[Literal["rank", "date", "both"], str] = {
    "rank": "r",
    "date": "d",
    "both": "b",
}
_CHAR_TO_MODE: dict[str, Literal["rank", "date", "both"]] = {
    "r": "rank",
    "d": "date",
    "b": "both",
}


def _build_results_keyboard(
    short_hash: str,
    *,
    mode: Literal["rank", "date", "both"],
    threshold: float,
    include_watch: bool = True,
) -> InlineKeyboardMarkup:
    """Build inline keyboard with strictly <= 64-byte callback_data payloads."""
    thresh_int = max(0, min(100, int(round(threshold))))
    mode_char = _MODE_TO_CHAR[mode]

    row_views: list[InlineKeyboardButton] = []
    if mode != "date":
        row_views.append(
            InlineKeyboardButton(
                "📅 By Date",
                callback_data=f"v:{short_hash}:d:{thresh_int}",
            )
        )
    if mode != "rank":
        row_views.append(
            InlineKeyboardButton(
                "🏆 By Rank",
                callback_data=f"v:{short_hash}:r:{thresh_int}",
            )
        )
    if mode != "both":
        row_views.append(
            InlineKeyboardButton(
                "🔀 Both",
                callback_data=f"v:{short_hash}:b:{thresh_int}",
            )
        )

    row_thresh: list[InlineKeyboardButton] = []
    if thresh_int > 0:
        lower = max(0, thresh_int - 10)
        row_thresh.append(
            InlineKeyboardButton(
                f"🔽 Score {lower}",
                callback_data=f"v:{short_hash}:{mode_char}:{lower}",
            )
        )
    if thresh_int < 100:
        higher = min(100, thresh_int + 10)
        row_thresh.append(
            InlineKeyboardButton(
                f"🔼 Score {higher}",
                callback_data=f"v:{short_hash}:{mode_char}:{higher}",
            )
        )

    row_actions = [
        InlineKeyboardButton("🔄 Refresh", callback_data=f"rf:{short_hash}"),
    ]
    if include_watch:
        row_actions.append(
            InlineKeyboardButton("👀 Watch Seats", callback_data=f"wa:{short_hash}")
        )

    rows = [r for r in (row_views, row_thresh, row_actions) if r]
    return InlineKeyboardMarkup(rows)


async def _safe_edit_text(
    target: Any,
    text: str,
    *,
    parse_mode: str = "HTML",
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    try:
        if hasattr(target, "edit_message_text"):
            await target.edit_message_text(
                text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            )
        else:
            await target.edit_text(
                text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            )
    except BadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return
        raise
    except RetryAfter:
        return
    except TelegramError:
        return


class AMCPrivateBot:
    """Single-user fail-closed Telegram Bot controller for NYC AMC Finder."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        orchestrator: Orchestrator | None = None,
        showtime_provider: Any | None = None,
        seatmap_fetcher: Any | None = None,
        cache_store: CacheStore | None = None,
        progress_throttle_s: float = 1.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings if settings is not None else load_settings()
        if (
            self._settings.allowed_telegram_user_id is None
            or self._settings.allowed_telegram_user_id <= 0
        ):
            raise ValueError(
                "ALLOWED_TELEGRAM_USER_ID must be configured as a positive integer."
            )
        self._allowed_user_id: int = int(self._settings.allowed_telegram_user_id)
        self._orchestrator = orchestrator
        self._showtime_provider = showtime_provider
        self._seatmap_fetcher = seatmap_fetcher
        self._cache_store = cache_store
        self._owns_cache_store = cache_store is None and orchestrator is None
        self._progress_throttle_s = float(progress_throttle_s)
        self._clock_fn = clock_fn
        self._search_lock = asyncio.Lock()

    @property
    def allowed_user_id(self) -> int:
        return self._allowed_user_id

    @property
    def settings(self) -> Settings:
        return self._settings

    def _is_authorized(self, update: Any) -> bool:
        user = getattr(update, "effective_user", None)
        uid = getattr(user, "id", None) if user is not None else None
        if uid != self._allowed_user_id:
            logger.warning("Rejected unauthorized Telegram update from user_id=%r", uid)
            return False
        return True

    def _get_cache_store(self) -> CacheStore:
        if self._cache_store is None:
            self._cache_store = CacheStore(self._settings.db_path)
        return self._cache_store

    def _get_orchestrator(self) -> Orchestrator:
        if self._orchestrator is not None:
            return self._orchestrator
        return Orchestrator(
            self._settings,
            cache_store=self._get_cache_store(),
            showtime_provider=self._showtime_provider,
            seatmap_fetcher=self._seatmap_fetcher,
        )

    def close(self) -> None:
        if self._owns_cache_store and self._cache_store is not None:
            self._cache_store.close()
            self._cache_store = None

    def _remember_query(
        self,
        context: Any,
        query: ShowtimeQuery,
        *,
        unicode_blocks: bool = True,
        heatmap_limit: int = 3,
        compact: bool = False,
    ) -> str:
        short_hash = query.short_hash()
        bot_data = getattr(context, "bot_data", None)
        if isinstance(bot_data, dict):
            queries = bot_data.setdefault("queries", {})
            queries[short_hash] = query
            prefs = bot_data.setdefault("query_prefs", {})
            prefs[short_hash] = {
                "unicode_blocks": unicode_blocks,
                "heatmap_limit": heatmap_limit,
                "compact": compact,
            }
        return short_hash

    def _lookup_query_prefs(
        self,
        context: Any,
        short_hash: str,
    ) -> tuple[ShowtimeQuery | None, dict[str, Any]]:
        bot_data = getattr(context, "bot_data", None)
        pref_dict: dict[str, Any] = {
            "unicode_blocks": True,
            "heatmap_limit": 3,
            "compact": False,
        }
        if isinstance(bot_data, dict):
            prefs = bot_data.get("query_prefs", {})
            if short_hash in prefs:
                pref_dict["unicode_blocks"] = bool(prefs[short_hash].get("unicode_blocks", True))
                pref_dict["heatmap_limit"] = int(prefs[short_hash].get("heatmap_limit", 3))
                pref_dict["compact"] = bool(prefs[short_hash].get("compact", False))
            q = bot_data.get("queries", {}).get(short_hash)
            if q is not None:
                return q, pref_dict
        view = self._get_orchestrator().get_cached_view(short_hash)
        if view is not None:
            return view[0].query, pref_dict
        return None, pref_dict

    def _lookup_query(self, context: Any, short_hash: str) -> tuple[ShowtimeQuery | None, bool]:
        q, prefs = self._lookup_query_prefs(context, short_hash)
        return q, bool(prefs["unicode_blocks"])

    async def start_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is None:
            return
        text = (
            "🎬 <b>NYC AMC Showtime &amp; Sightline Finder</b>\n\n"
            "<b>Commands:</b>\n"
            "• <code>/find Dune: Part Two --party 2 --format imax</code>\n"
            "• <code>/find \"The Brutalist\" --date tomorrow --borough manhattan --format dolby</code>\n"
            "• <code>/view &lt;hash&gt; [min_score] [rank|date|both]</code> — zero-scrape toggle\n"
            "• <code>/watch &lt;movie&gt; [--interval 15]</code> — alert on dropped/improved seats\n"
            "• <code>/watches</code> — list active seat watches\n"
            "• <code>/unwatch [hash|all]</code> — stop seat watches\n"
            "• <code>/theaters [borough]</code> — list NYC AMC venues\n"
            "• <code>/cancel</code> — clear pending prompt\n\n"
            "You can also send a plain message like <code>Dune --party 2 --format dolby</code>."
        )
        await msg.reply_text(text, parse_mode="HTML")

    async def help_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        await self.start_command(update, context)

    async def cancel_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        user_data = getattr(context, "user_data", None)
        if isinstance(user_data, dict):
            user_data.pop("awaiting_find", None)
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is not None:
            await msg.reply_text("Cleared pending search state.")

    async def theaters_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is None:
            return

        args = list(getattr(context, "args", None) or [])
        borough_filter = " ".join(args).strip().casefold() if args else None
        registry = load_registry(self._settings.registry_path)

        lines = ["🏛️ <b>NYC AMC Venues</b>"]
        for t in registry.active_theaters():
            if borough_filter and borough_filter not in t.borough.casefold():
                continue
            fmts = html.escape(", ".join(f.value for f in t.formats), quote=True)
            seats = html.escape(", ".join(s.value for s in t.seating), quote=True)
            lines.append(
                f"• <b>{html.escape(t.name, quote=True)}</b> ({html.escape(t.borough, quote=True)})\n"
                f"  <code>{html.escape(t.slug, quote=True)}</code> • {fmts} • {seats}"
            )
        if len(lines) == 1:
            lines.append("No active NYC AMC theaters matched that borough filter.")
        await msg.reply_text("\n".join(lines)[:4096], parse_mode="HTML")

    async def _run_and_present_search(
        self,
        reply_target: Any,
        context: Any,
        query: ShowtimeQuery,
        *,
        fresh: bool = False,
        fresh_showtimes: bool = False,
        unicode_blocks: bool = True,
        heatmap_limit: int = 3,
        compact: bool = False,
    ) -> None:
        short_hash = self._remember_query(
            context,
            query,
            unicode_blocks=unicode_blocks,
            heatmap_limit=heatmap_limit,
            compact=compact,
        )
        orch = self._get_orchestrator()

        initial_evt = SearchProgressEvent(
            stage="stage1",
            message=f"Starting search for '{query.movie_query}'...",
            query_hash=query.query_hash(),
        )
        status_msg = await reply_target.reply_text(
            render_telegram_progress(initial_evt),
            parse_mode="HTML",
        )
        if self._search_lock.locked():
            await _safe_edit_text(
                status_msg,
                "⏳ Another search or watch sweep is finishing — queued your search...",
                parse_mode="HTML",
            )

        last_stage = initial_evt.stage
        last_edit_at = self._clock_fn()
        final_event: SearchProgressEvent | None = None

        try:
            async with self._search_lock:
                async with contextlib.aclosing(
                    orch.run_search(query, fresh=fresh, fresh_showtimes=fresh_showtimes)
                ) as stream:
                    async for event in stream:
                        if event.is_final:
                            final_event = event
                            break
                        now = self._clock_fn()
                        stage_changed = event.stage != last_stage
                        if stage_changed or (now - last_edit_at) >= self._progress_throttle_s:
                            await _safe_edit_text(
                                status_msg,
                                render_telegram_progress(event),
                                parse_mode="HTML",
                            )
                            last_stage = event.stage
                            last_edit_at = now
        except Exception as exc:
            logger.exception("Search failed for query=%s", short_hash)
            detail = html.escape(str(exc) or type(exc).__name__, quote=True)[:300]
            await _safe_edit_text(
                status_msg,
                f"❌ <b>Search failed:</b> <code>{detail}</code>\nPlease retry in a moment.",
                parse_mode="HTML",
            )
            return

        if final_event is None:
            await _safe_edit_text(
                status_msg,
                "❌ Search ended unexpectedly without results.",
                parse_mode="HTML",
            )
            return

        chunks = render_telegram_html(
            final_event.results,
            final_event.diagnostic,
            query,
            view_mode=query.group_by,
            min_score=query.min_sightline_score,
            heatmap_limit=heatmap_limit,
            unicode_blocks=unicode_blocks,
            compact=compact,
        )
        keyboard = _build_results_keyboard(
            short_hash,
            mode=query.group_by,
            threshold=query.min_sightline_score,
        )
        await _safe_edit_text(
            status_msg,
            chunks[0],
            parse_mode="HTML",
            reply_markup=keyboard if len(chunks) == 1 else None,
        )
        for idx, extra in enumerate(chunks[1:], start=1):
            is_last = idx == len(chunks) - 1
            await reply_target.reply_text(
                extra,
                parse_mode="HTML",
                reply_markup=keyboard if is_last else None,
            )

    async def find_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is None:
            return

        args = list(getattr(context, "args", None) or [])
        if not args:
            user_data = getattr(context, "user_data", None)
            if isinstance(user_data, dict):
                user_data["awaiting_find"] = True
            await msg.reply_text(
                "What movie and options should I search?\n"
                "Example: <code>Dune: Part Two --party 2 --format imax --date today</code>\n"
                "Send /cancel to abort.",
                parse_mode="HTML",
            )
            return

        try:
            parsed = parse_bot_query_args(args)
        except (ValueError, ValidationError) as exc:
            await msg.reply_text(
                f"❌ <b>Invalid query:</b> {html.escape(str(exc), quote=True)}",
                parse_mode="HTML",
            )
            return

        await self._run_and_present_search(
            msg,
            context,
            parsed.query,
            fresh=parsed.fresh,
            fresh_showtimes=parsed.fresh_showtimes,
            unicode_blocks=parsed.unicode_blocks,
            heatmap_limit=parsed.heatmap_limit,
            compact=parsed.compact,
        )

    async def text_handler(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is None:
            return
        raw_text = (getattr(msg, "text", None) or "").strip()
        if not raw_text or raw_text.startswith("/"):
            return

        user_data = getattr(context, "user_data", None)
        if isinstance(user_data, dict):
            user_data.pop("awaiting_find", None)

        try:
            parsed = parse_bot_query_args(raw_text)
        except (ValueError, ValidationError) as exc:
            await msg.reply_text(
                f"❌ <b>Invalid query:</b> {html.escape(str(exc), quote=True)}",
                parse_mode="HTML",
            )
            return

        await self._run_and_present_search(
            msg,
            context,
            parsed.query,
            fresh=parsed.fresh,
            fresh_showtimes=parsed.fresh_showtimes,
            unicode_blocks=parsed.unicode_blocks,
            heatmap_limit=parsed.heatmap_limit,
            compact=parsed.compact,
        )

    async def view_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is None:
            return

        args = list(getattr(context, "args", None) or [])
        if not args:
            await msg.reply_text(
                "Usage: <code>/view &lt;short_hash&gt; [min_score] [rank|date|both]</code>",
                parse_mode="HTML",
            )
            return

        short_hash = args[0].strip().lower()
        min_score: float | None = None
        mode_override: Literal["rank", "date", "both"] | None = None

        for tok in args[1:]:
            low = tok.strip().lower()
            if low in ("rank", "date", "both"):
                mode_override = low  # type: ignore[assignment]
            else:
                try:
                    min_score = float(low)
                except ValueError:
                    await msg.reply_text(
                        f"❌ Unrecognized /view argument: <code>{html.escape(tok, quote=True)}</code>",
                        parse_mode="HTML",
                    )
                    return

        orch = self._get_orchestrator()
        view = orch.get_cached_view(
            short_hash,
            min_sightline_score=min_score,
            group_by=mode_override,
        )
        if view is None:
            await msg.reply_text(
                f"⏳ Snapshot <code>{html.escape(short_hash, quote=True)}</code> not found or expired.",
                parse_mode="HTML",
            )
            return

        snap, results, diag = view
        eff_mode = mode_override or snap.query.group_by
        eff_thresh = snap.query.min_sightline_score if min_score is None else min_score
        _, prefs = self._lookup_query_prefs(context, snap.query.short_hash())
        chunks = render_telegram_html(
            results,
            diag,
            snap.query,
            view_mode=eff_mode,
            min_score=eff_thresh,
            heatmap_limit=prefs["heatmap_limit"],
            unicode_blocks=prefs["unicode_blocks"],
            compact=prefs["compact"],
        )
        keyboard = _build_results_keyboard(
            snap.query.short_hash(),
            mode=eff_mode,
            threshold=eff_thresh,
        )
        for idx, chunk in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            await msg.reply_text(
                chunk,
                parse_mode="HTML",
                reply_markup=keyboard if is_last else None,
            )

    def _schedule_watch(
        self,
        context: Any,
        *,
        chat_id: int,
        user_id: int,
        query: ShowtimeQuery,
        interval_minutes: int,
        unicode_blocks: bool = True,
        heatmap_limit: int = 3,
        compact: bool = False,
        fresh_showtimes: bool = False,
    ) -> str:
        short_hash = self._remember_query(
            context,
            query,
            unicode_blocks=unicode_blocks,
            heatmap_limit=heatmap_limit,
            compact=compact,
        )
        job_name = f"watch:{chat_id}:{short_hash}"
        job_queue = getattr(context, "job_queue", None)
        if job_queue is None:
            raise RuntimeError("JobQueue is not available in this bot runtime.")

        for existing in job_queue.get_jobs_by_name(job_name):
            existing.schedule_removal()

        job_data = {
            "short_hash": short_hash,
            "chat_id": chat_id,
            "user_id": user_id,
            "query": query,
            "interval_minutes": interval_minutes,
            "unicode_blocks": unicode_blocks,
            "heatmap_limit": heatmap_limit,
            "compact": compact,
            "fresh_showtimes": fresh_showtimes,
            "seen_scores": {},
        }
        job_queue.run_repeating(
            self._watch_tick_callback,
            interval=timedelta(minutes=interval_minutes),
            first=interval_minutes * 60,
            data=job_data,
            name=job_name,
            chat_id=chat_id,
            user_id=user_id,
        )

        chat_data = getattr(context, "chat_data", None)
        if isinstance(chat_data, dict):
            watches = chat_data.setdefault("watches", {})
            watches[short_hash] = {
                "short_hash": short_hash,
                "movie_query": query.movie_query,
                "start_date": query.start_date.isoformat(),
                "end_date": query.end_date.isoformat(),
                "min_sightline_score": query.min_sightline_score,
                "interval_minutes": interval_minutes,
                "job_name": job_name,
            }
        return short_hash

    async def _watch_tick_callback(self, context: ContextTypes.DEFAULT_TYPE | Any) -> None:
        job = getattr(context, "job", None)
        if job is None or not isinstance(getattr(job, "data", None), dict):
            return
        data = job.data
        query: ShowtimeQuery = data["query"]
        short_hash: str = data["short_hash"]
        chat_id: int = int(data["chat_id"])
        unicode_blocks: bool = bool(data.get("unicode_blocks", True))
        heatmap_limit: int = int(data.get("heatmap_limit", 3))
        compact: bool = bool(data.get("compact", False))
        fresh_showtimes: bool = bool(data.get("fresh_showtimes", False))
        seen_scores: dict[str, float] = data.setdefault("seen_scores", {})

        today_ny = datetime.now(NY_TZ).date()
        if today_ny > query.end_date:
            job.schedule_removal()
            chat_data = getattr(context, "chat_data", None)
            if isinstance(chat_data, dict):
                chat_data.get("watches", {}).pop(short_hash, None)
            await context.bot.send_message(
                chat_id=chat_id,
                text=(
                    f"⏹️ Seat watch for <b>{html.escape(query.movie_query, quote=True)}</b> "
                    f"(<code>{short_hash}</code>) expired after {query.end_date.isoformat()}."
                ),
                parse_mode="HTML",
            )
            return

        orch = self._get_orchestrator()
        async with self._search_lock:
            final_event = await orch.search(
                query, fresh=True, fresh_showtimes=fresh_showtimes
            )
        qualifying = final_event.results
        if not qualifying:
            seen_scores.clear()
            return

        improved = []
        for item in qualifying:
            sid = item.showtime.showtime_id
            prev = seen_scores.get(sid)
            if prev is None or (item.block_score - prev) >= 1.0:
                improved.append(item)

        seen_scores.clear()
        for item in qualifying:
            seen_scores[item.showtime.showtime_id] = item.block_score

        if not improved:
            return

        chunks = render_telegram_html(
            qualifying,
            final_event.diagnostic,
            query,
            view_mode=query.group_by,
            min_score=query.min_sightline_score,
            heatmap_limit=heatmap_limit,
            unicode_blocks=unicode_blocks,
            compact=compact,
        )
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "🛑 Stop Watch",
                        callback_data=f"un:{short_hash}",
                    ),
                    InlineKeyboardButton(
                        "📅 By Date",
                        callback_data=f"v:{short_hash}:d:{int(round(query.min_sightline_score))}",
                    ),
                ]
            ]
        )
        alert_prefix = (
            f"🚨 <b>Seat Watch Alert</b> — <b>{html.escape(query.movie_query, quote=True)}</b>\n"
            f"Found {len(improved)} new/improved qualifying showtime(s)!\n\n"
        )
        first_chunk = alert_prefix + chunks[0]
        if len(first_chunk) <= 4096:
            all_msgs = [first_chunk, *chunks[1:]]
        else:
            all_msgs = [alert_prefix.strip(), *chunks]

        for idx, text in enumerate(all_msgs):
            is_last = idx == len(all_msgs) - 1
            await context.bot.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode="HTML",
                reply_markup=keyboard if is_last else None,
            )

    async def watch_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        chat = getattr(update, "effective_chat", None)
        user = getattr(update, "effective_user", None)
        if msg is None or chat is None or user is None:
            return

        args = list(getattr(context, "args", None) or [])
        if not args:
            await msg.reply_text(
                "Usage: <code>/watch &lt;movie&gt; [--date YYYY-MM-DD] [--party 2] [--interval 15]</code>",
                parse_mode="HTML",
            )
            return

        try:
            parsed = parse_bot_query_args(args)
        except (ValueError, ValidationError) as exc:
            await msg.reply_text(
                f"❌ <b>Invalid watch query:</b> {html.escape(str(exc), quote=True)}",
                parse_mode="HTML",
            )
            return

        short_hash = self._schedule_watch(
            context,
            chat_id=int(chat.id),
            user_id=int(user.id),
            query=parsed.query,
            interval_minutes=parsed.interval_minutes,
            unicode_blocks=parsed.unicode_blocks,
            heatmap_limit=parsed.heatmap_limit,
            compact=parsed.compact,
            fresh_showtimes=parsed.fresh_showtimes,
        )
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton("🛑 Stop Watch", callback_data=f"un:{short_hash}")]]
        )
        await msg.reply_text(
            f"👀 Watching <b>{html.escape(parsed.query.movie_query, quote=True)}</b> "
            f"({parsed.query.start_date.isoformat()} to {parsed.query.end_date.isoformat()}, "
            f"Seat ≥ <code>{parsed.query.min_sightline_score:.0f}</code>) "
            f"every <code>{parsed.interval_minutes}m</code>.\n"
            f"Watch ID: <code>{short_hash}</code>",
            parse_mode="HTML",
            reply_markup=keyboard,
        )

    async def watches_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        if msg is None:
            return
        watches = (getattr(context, "chat_data", None) or {}).get("watches", {})
        if not watches:
            await msg.reply_text("No active seat watches.")
            return

        lines = ["👀 <b>Active Seat Watches</b>"]
        buttons: list[list[InlineKeyboardButton]] = []
        for sh, info in watches.items():
            lines.append(
                f"• <code>{sh}</code> — <b>{html.escape(str(info['movie_query']), quote=True)}</b> "
                f"({info['start_date']}..{info['end_date']}, "
                f"Seat ≥ {info['min_sightline_score']:.0f}, every {info['interval_minutes']}m)"
            )
            buttons.append(
                [InlineKeyboardButton(f"🛑 Stop {sh}", callback_data=f"un:{sh}")]
            )
        await msg.reply_text(
            "\n".join(lines),
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(buttons),
        )

    async def unwatch_command(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        msg = getattr(update, "effective_message", None) or getattr(update, "message", None)
        chat = getattr(update, "effective_chat", None)
        if msg is None or chat is None:
            return

        args = list(getattr(context, "args", None) or [])
        target = args[0].strip().lower() if args else "all"
        removed_count = self._remove_watches(context, chat_id=int(chat.id), target=target)
        if removed_count == 0:
            await msg.reply_text("No matching active watch found.")
        else:
            await msg.reply_text(f"🛑 Stopped {removed_count} seat watch(es).")

    def _remove_watches(self, context: Any, *, chat_id: int, target: str) -> int:
        job_queue = getattr(context, "job_queue", None)
        chat_data = getattr(context, "chat_data", None)
        watches = chat_data.get("watches", {}) if isinstance(chat_data, dict) else {}

        keys_to_remove = (
            list(watches.keys())
            if target == "all"
            else ([target] if target in watches else [target])
        )
        removed = 0
        for sh in keys_to_remove:
            job_name = f"watch:{chat_id}:{sh}"
            if job_queue is not None:
                jobs = job_queue.get_jobs_by_name(job_name)
                for job in jobs:
                    job.schedule_removal()
                    removed += 1
            if sh in watches:
                watches.pop(sh, None)
                if removed == 0:
                    removed += 1
        return removed

    async def callback_handler(
        self,
        update: Update | Any,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        if not self._is_authorized(update):
            return
        cb = getattr(update, "callback_query", None)
        if cb is None:
            return
        data = str(getattr(cb, "data", "") or "")

        if data.startswith("v:"):
            parts = data.split(":")
            if len(parts) != 4:
                await cb.answer("Invalid view action.", show_alert=True)
                return
            _, short_hash, mode_char, thresh_raw = parts
            mode = _CHAR_TO_MODE.get(mode_char)
            if mode is None:
                await cb.answer("Invalid view mode.", show_alert=True)
                return
            try:
                threshold = float(int(thresh_raw))
            except ValueError:
                await cb.answer("Invalid score threshold.", show_alert=True)
                return

            orch = self._get_orchestrator()
            view = orch.get_cached_view(
                short_hash,
                min_sightline_score=threshold,
                group_by=mode,
            )
            if view is None:
                await cb.answer(
                    "Snapshot expired. Tap Refresh or run /find again.",
                    show_alert=True,
                )
                return

            snap, results, diag = view
            _, prefs = self._lookup_query_prefs(context, short_hash)
            chunks = render_telegram_html(
                results,
                diag,
                snap.query,
                view_mode=mode,
                min_score=threshold,
                heatmap_limit=prefs["heatmap_limit"],
                unicode_blocks=prefs["unicode_blocks"],
                compact=prefs["compact"],
            )
            keyboard = _build_results_keyboard(
                short_hash,
                mode=mode,
                threshold=threshold,
            )
            await _safe_edit_text(
                cb,
                chunks[0],
                parse_mode="HTML",
                reply_markup=keyboard if len(chunks) == 1 else None,
            )
            if len(chunks) > 1 and getattr(cb, "message", None) is not None:
                for idx, extra in enumerate(chunks[1:], start=1):
                    is_last = idx == len(chunks) - 1
                    await cb.message.reply_text(
                        extra,
                        parse_mode="HTML",
                        reply_markup=keyboard if is_last else None,
                    )
            await cb.answer(f"View: {mode}, Seat ≥ {int(threshold)}")
            return

        if data.startswith("rf:"):
            short_hash = data[3:]
            query, prefs = self._lookup_query_prefs(context, short_hash)
            if query is None:
                await cb.answer("Query no longer in cache. Run /find again.", show_alert=True)
                return
            await cb.answer("Refreshing live seat maps...")
            target_msg = getattr(cb, "message", None) or getattr(update, "effective_message", None)
            if target_msg is not None:
                await self._run_and_present_search(
                    target_msg,
                    context,
                    query,
                    fresh=True,
                    unicode_blocks=prefs["unicode_blocks"],
                    heatmap_limit=prefs["heatmap_limit"],
                    compact=prefs["compact"],
                )
            return

        if data.startswith("wa:"):
            short_hash = data[3:]
            query, prefs = self._lookup_query_prefs(context, short_hash)
            chat = getattr(update, "effective_chat", None)
            user = getattr(update, "effective_user", None)
            if query is None or chat is None or user is None:
                await cb.answer("Could not start watch; run /watch directly.", show_alert=True)
                return
            self._schedule_watch(
                context,
                chat_id=int(chat.id),
                user_id=int(user.id),
                query=query,
                interval_minutes=15,
                unicode_blocks=prefs["unicode_blocks"],
                heatmap_limit=prefs["heatmap_limit"],
                compact=prefs["compact"],
            )
            await cb.answer(f"Watching {query.movie_query} every 15m!")
            if getattr(cb, "message", None) is not None:
                stop_kb = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("🛑 Stop Watch", callback_data=f"un:{short_hash}")]]
                )
                await cb.message.reply_text(
                    f"👀 Started seat watch <code>{short_hash}</code> for "
                    f"<b>{html.escape(query.movie_query, quote=True)}</b> (every 15m).",
                    parse_mode="HTML",
                    reply_markup=stop_kb,
                )
            return

        if data.startswith("un:"):
            short_hash = data[3:]
            chat = getattr(update, "effective_chat", None)
            chat_id = int(chat.id) if chat is not None else self._allowed_user_id
            removed = self._remove_watches(context, chat_id=chat_id, target=short_hash)
            if removed > 0:
                await cb.answer("Stopped seat watch.")
                await _safe_edit_text(
                    cb,
                    f"🛑 Seat watch <code>{html.escape(short_hash, quote=True)}</code> stopped.",
                    parse_mode="HTML",
                    reply_markup=None,
                )
            else:
                await cb.answer("Watch already stopped.")
            return

        await cb.answer("Unknown action.", show_alert=True)

    async def error_handler(
        self,
        update: object,
        context: ContextTypes.DEFAULT_TYPE | Any,
    ) -> None:
        logger.exception("Unhandled Telegram bot error", exc_info=getattr(context, "error", None))
        if update is not None and self._is_authorized(update):
            msg = getattr(update, "effective_message", None)
            if msg is not None:
                with contextlib.suppress(Exception):
                    err = getattr(context, "error", None)
                    detail = html.escape(str(err or "Unexpected error"), quote=True)
                    await msg.reply_text(
                        f"⚠️ <b>Error:</b> <code>{detail[:300]}</code>",
                        parse_mode="HTML",
                    )


def build_application(
    settings: Settings | None = None,
    *,
    bot: AMCPrivateBot | None = None,
) -> Application:
    """Build a configured python-telegram-bot Application with strict user filtering."""
    resolved = settings if settings is not None else load_settings()
    if not resolved.telegram_bot_token:
        raise ValueError("TELEGRAM_BOT_TOKEN must be configured.")
    if resolved.allowed_telegram_user_id is None or resolved.allowed_telegram_user_id <= 0:
        raise ValueError("ALLOWED_TELEGRAM_USER_ID must be configured as a positive integer.")

    controller = bot if bot is not None else AMCPrivateBot(resolved)
    app = ApplicationBuilder().token(resolved.telegram_bot_token).build()
    app.bot_data["controller"] = controller

    app.add_handler(CommandHandler("start", controller.start_command))
    app.add_handler(CommandHandler("help", controller.help_command))
    app.add_handler(CommandHandler(["find", "search"], controller.find_command))
    app.add_handler(CommandHandler("view", controller.view_command))
    app.add_handler(CommandHandler("watch", controller.watch_command))
    app.add_handler(CommandHandler("watches", controller.watches_command))
    app.add_handler(CommandHandler("unwatch", controller.unwatch_command))
    app.add_handler(CommandHandler("theaters", controller.theaters_command))
    app.add_handler(CommandHandler("cancel", controller.cancel_command))
    app.add_handler(CallbackQueryHandler(controller.callback_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, controller.text_handler))
    app.add_error_handler(controller.error_handler)
    return app


def run_telegram_bot(settings: Settings | None = None) -> None:
    """Run the private Telegram bot via long polling."""
    resolved = settings if settings is not None else load_settings()
    controller = AMCPrivateBot(resolved)
    try:
        application = build_application(resolved, bot=controller)
        application.run_polling(drop_pending_updates=True)
    finally:
        controller.close()


__all__ = [
    "AMCPrivateBot",
    "build_application",
    "run_telegram_bot",
]
