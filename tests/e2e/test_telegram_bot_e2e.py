"""Offline end-to-end tests for the private Telegram bot (`src/interfaces/telegram_bot.py`)."""

from __future__ import annotations

import asyncio
import socket
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any

import httpx
import pytest

from src.app.cache_store import CacheStore
from src.app.orchestrator import Orchestrator
from src.config import Settings
from src.ingestion.rate_governor import RateGovernor
from src.interfaces.telegram_bot import AMCPrivateBot, build_application
from src.models.schemas import NY_TZ, FormatEnum, SeatingEnum
from tests.e2e.conftest import (
    ScriptedSequence,
    TelegramTranscript,
    assert_callback_data_under_64_bytes,
    flatten_buttons,
    make_raw_amc_payload,
    make_showtime_candidate,
)

ALLOWED_TELEGRAM_TAGS = frozenset(
    {"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre", "a"}
)


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    real_socket = socket.socket

    def _deny_inet(*args: Any, **kwargs: Any) -> Any:
        family = kwargs.get("family", args[0] if args else socket.AF_INET)
        if family == socket.AF_UNIX:
            return real_socket(*args, **kwargs)
        raise AssertionError("Network calls are strictly forbidden in offline E2E Telegram tests")

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network calls are strictly forbidden in offline E2E Telegram tests")

    monkeypatch.setattr(socket, "socket", _deny_inet)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", _deny)
    monkeypatch.setattr(httpx.AsyncClient, "request", _deny)


class _StrictTelegramHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in ALLOWED_TELEGRAM_TAGS, f"Unsupported Telegram HTML tag: <{tag}>"
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack[-1] == tag, f"Unbalanced tag </{tag}>"
        self.stack.pop()


def _assert_valid_telegram_message(text: str, reply_markup: Any = None) -> None:
    assert 1 <= len(text) <= 4096
    parser = _StrictTelegramHTMLParser()
    parser.feed(text)
    parser.close()
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"
    if reply_markup is not None:
        assert_callback_data_under_64_bytes(reply_markup)


def _build_fixture_bot(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    *,
    showtimes_map: dict[Any, Any] | None = None,
    seatmaps_map: dict[Any, Any] | None = None,
) -> tuple[AMCPrivateBot, Any, Any]:
    p_imax = make_raw_amc_payload(archetype="lincoln_square_imax", prefer_fixture=True)
    p_dolby = make_raw_amc_payload(archetype="dolby_split_level", prefer_fixture=True)
    p_laser = make_raw_amc_payload(archetype="standard_stadium_laser", prefer_fixture=True)
    p_rec = make_raw_amc_payload(archetype="small_recliner", prefer_fixture=True)

    day = date(2026, 12, 1)
    cands_lincoln = [
        make_showtime_candidate(
            showtime_id=p_imax["showtime_id"],
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.IMAX_LASER],
            seating=[SeatingEnum.RESERVED],
        ),
        make_showtime_candidate(
            showtime_id=p_dolby["showtime_id"],
            theater_slug="amc-lincoln-square-13",
            starts_at_utc=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
            formats=[FormatEnum.DOLBY],
            seating=[SeatingEnum.RECLINER],
        ),
    ]
    cand_orpheum = make_showtime_candidate(
        showtime_id=p_laser["showtime_id"],
        theater_slug="amc-orpheum-7",
        starts_at_utc=datetime(2026, 12, 2, 5, 10, tzinfo=timezone.utc),  # Dec 2 NY
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.CLUB_ROCKER],
    )
    cand_84th = make_showtime_candidate(
        showtime_id=p_rec["showtime_id"],
        theater_slug="amc-84th-street-6",
        starts_at_utc=datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc),  # Dec 1 NY
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )

    provider = fake_showtime_provider(
        showtimes_map
        if showtimes_map is not None
        else {
            ("amc-lincoln-square-13", day): cands_lincoln,
            ("amc-orpheum-7", day): [cand_orpheum],
            ("amc-orpheum-7", date(2026, 12, 2)): [cand_orpheum],
            ("amc-84th-street-6", day): [cand_84th],
        }
    )
    fetcher = fake_seatmap_fetcher(
        seatmaps_map
        if seatmaps_map is not None
        else {
            p_imax["showtime_id"]: p_imax,
            p_dolby["showtime_id"]: p_dolby,
            p_laser["showtime_id"]: p_laser,
            p_rec["showtime_id"]: p_rec,
        }
    )
    orch = Orchestrator(
        isolated_settings,
        cache_store=cache_store,
        showtime_provider=provider,
        seatmap_fetcher=fetcher,
        rate_governor_factory=lambda cap: RateGovernor(
            max_seat_fetches=cap, min_jitter_s=0.0, max_jitter_s=0.0
        ),
    )
    bot = AMCPrivateBot(
        isolated_settings,
        orchestrator=orch,
        cache_store=cache_store,
        progress_throttle_s=0.0,
    )
    return bot, provider, fetcher


def test_bot_fail_closed_configuration(isolated_settings: Settings) -> None:
    no_uid = isolated_settings.model_copy(update={"allowed_telegram_user_id": None})
    with pytest.raises(ValueError, match="ALLOWED_TELEGRAM_USER_ID"):
        AMCPrivateBot(no_uid)

    no_tok = isolated_settings.model_copy(update={"telegram_bot_token": None})
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        build_application(no_tok)


async def test_bot_rejects_unauthorized_users_on_all_handlers(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    telegram_transcript: TelegramTranscript,
    telegram_update_factory: Any,
    telegram_context_factory: Any,
) -> None:
    bot, provider, fetcher = _build_fixture_bot(
        isolated_settings, cache_store, fake_showtime_provider, fake_seatmap_fetcher
    )
    intruder_id = 999_888_777

    for cmd_text, handler in [
        ("/start", bot.start_command),
        ("/help", bot.help_command),
        ("/theaters manhattan", bot.theaters_command),
        ("/find Dune --date 2026-12-01", bot.find_command),
        ("/view deadbeef1234", bot.view_command),
        ("/watch Dune --date 2026-12-01", bot.watch_command),
        ("/watches", bot.watches_command),
        ("/unwatch all", bot.unwatch_command),
        ("/cancel", bot.cancel_command),
        ("Dune --party 2", bot.text_handler),
    ]:
        upd = telegram_update_factory(intruder_id, text=cmd_text)
        ctx = telegram_context_factory(update=upd)
        await handler(upd, ctx)
        assert ctx.job_queue.jobs == []

    cb_upd = telegram_update_factory(intruder_id, callback_data="v:deadbeef1234:d:65")
    cb_ctx = telegram_context_factory(update=cb_upd)
    await bot.callback_handler(cb_upd, cb_ctx)

    assert telegram_transcript.timeline == []
    assert telegram_transcript.callback_answers == []
    assert provider.call_log == []
    assert fetcher.fetch_log == []


async def test_bot_find_progress_inline_toggles_and_refresh(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    telegram_transcript: TelegramTranscript,
    telegram_update_factory: Any,
    telegram_context_factory: Any,
) -> None:
    bot, provider, fetcher = _build_fixture_bot(
        isolated_settings, cache_store, fake_showtime_provider, fake_seatmap_fetcher
    )
    uid = isolated_settings.allowed_telegram_user_id
    assert uid is not None

    shared_ctx = telegram_context_factory()

    # /start & /theaters
    upd_start = telegram_update_factory(uid, text="/start")
    await bot.start_command(upd_start, telegram_context_factory(update=upd_start, bot_data=shared_ctx.bot_data))
    assert "NYC AMC Showtime" in telegram_transcript.last_message().text

    upd_th = telegram_update_factory(uid, text="/theaters bronx")
    await bot.theaters_command(upd_th, telegram_context_factory(update=upd_th))
    assert "AMC Bay Plaza Cinema 13" in telegram_transcript.last_message().text
    assert "Bronx" in telegram_transcript.last_message().text

    # /find with 4 real fixtures -> streaming progress edits + final HTML + inline keyboard
    find_cmd = (
        '/find "Dune: Part Two" --start 2026-12-01 --end 2026-12-02 '
        '--theater amc-lincoln-square-13 --theater amc-orpheum-7 --theater amc-84th-street-6 '
        '--party 2 --min-score 75'
    )
    upd_find = telegram_update_factory(uid, text=find_cmd)
    ctx_find = telegram_context_factory(
        update=upd_find,
        bot_data=shared_ctx.bot_data,
        chat_data=shared_ctx.chat_data,
        user_data=shared_ctx.user_data,
    )
    await bot.find_command(upd_find, ctx_find)

    assert len(telegram_transcript.edits) >= 2  # progress edits + final edit
    assert any("Searching NYC AMC" in m.text for m in telegram_transcript.timeline)
    final_msg = telegram_transcript.last_message()
    assert final_msg is not None
    _assert_valid_telegram_message(final_msg.text, final_msg.reply_markup)
    assert "AMC 84th Street 6" in final_msg.text
    assert "AMC Orpheum 7" not in final_msg.text
    assert len(provider.call_log) == 6
    assert len(fetcher.fetch_log) == 4

    # Zero-scrape inline toggle: tap "By Date" then "Score 65"
    buttons = flatten_buttons(final_msg.reply_markup)
    by_date_btn = next(b for b in buttons if "By Date" in b["text"])
    score_down_btn = next(b for b in buttons if "Score 65" in b["text"])

    provider.reset_log()
    fetcher.reset_log()

    cb_date = telegram_update_factory(uid, callback_data=by_date_btn["callback_data"], message_id=final_msg.message_id)
    await bot.callback_handler(
        cb_date,
        telegram_context_factory(update=cb_date, bot_data=shared_ctx.bot_data, chat_data=shared_ctx.chat_data),
    )
    assert provider.call_log == []
    assert fetcher.fetch_log == []
    after_date = telegram_transcript.last_message()
    assert after_date is not None
    _assert_valid_telegram_message(after_date.text, after_date.reply_markup)
    assert "2026-12-01" in after_date.text

    # Lower score to 65 via callback -> reveals AMC Orpheum 7 (70.11) with ZERO scrapes
    cb_score = telegram_update_factory(uid, callback_data=score_down_btn["callback_data"], message_id=final_msg.message_id)
    await bot.callback_handler(
        cb_score,
        telegram_context_factory(update=cb_score, bot_data=shared_ctx.bot_data, chat_data=shared_ctx.chat_data),
    )
    assert provider.call_log == []
    assert fetcher.fetch_log == []
    after_score = telegram_transcript.last_message()
    assert after_score is not None
    _assert_valid_telegram_message(after_score.text, after_score.reply_markup)
    assert "AMC Orpheum 7" in after_score.text

    # Refresh button re-scrapes Stage 3 seat maps (fresh=True)
    fetcher.reset_log()
    refresh_btn = next(b for b in flatten_buttons(after_score.reply_markup) if "Refresh" in b["text"])
    cb_rf = telegram_update_factory(uid, callback_data=refresh_btn["callback_data"], message_id=final_msg.message_id)
    await bot.callback_handler(
        cb_rf,
        telegram_context_factory(update=cb_rf, bot_data=shared_ctx.bot_data, chat_data=shared_ctx.chat_data),
    )
    assert len(fetcher.fetch_log) == 4


async def test_bot_no_maps_and_compact_preserves_prefs_on_toggle(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    telegram_transcript: TelegramTranscript,
    telegram_update_factory: Any,
    telegram_context_factory: Any,
) -> None:
    bot, provider, fetcher = _build_fixture_bot(
        isolated_settings, cache_store, fake_showtime_provider, fake_seatmap_fetcher
    )
    uid = isolated_settings.allowed_telegram_user_id
    assert uid is not None
    shared_ctx = telegram_context_factory()

    cmd = (
        '/find "Dune: Part Two" --start 2026-12-01 --end 2026-12-02 '
        '--theater amc-lincoln-square-13 --theater amc-orpheum-7 --theater amc-84th-street-6 '
        '--party 2 --min-score 65 --max-fetches 200 --no-maps --compact'
    )
    upd = telegram_update_factory(uid, text=cmd)
    ctx = telegram_context_factory(
        update=upd,
        bot_data=shared_ctx.bot_data,
        chat_data=shared_ctx.chat_data,
        user_data=shared_ctx.user_data,
    )
    await bot.find_command(upd, ctx)

    final_msg = telegram_transcript.last_message()
    assert final_msg is not None
    _assert_valid_telegram_message(final_msg.text, final_msg.reply_markup)
    assert "<pre>" not in final_msg.text
    assert "[SCREEN]" not in final_msg.text
    assert "AMC 84th Street 6" in final_msg.text
    assert "AMC Orpheum 7" in final_msg.text
    assert "Book " in final_msg.text

    # Toggling By Date preserves --no-maps and --compact with zero scrapes
    provider.reset_log()
    fetcher.reset_log()
    by_date_btn = next(b for b in flatten_buttons(final_msg.reply_markup) if "By Date" in b["text"])
    cb_date = telegram_update_factory(uid, callback_data=by_date_btn["callback_data"], message_id=final_msg.message_id)
    await bot.callback_handler(
        cb_date,
        telegram_context_factory(update=cb_date, bot_data=shared_ctx.bot_data, chat_data=shared_ctx.chat_data),
    )
    assert provider.call_log == []
    assert fetcher.fetch_log == []
    toggled = telegram_transcript.last_message()
    assert toggled is not None
    _assert_valid_telegram_message(toggled.text, toggled.reply_markup)
    assert "<pre>" not in toggled.text
    assert "2026-12-01" in toggled.text
    assert "2026-12-02" in toggled.text


async def test_bot_interactive_prompt_view_command_and_watch_alerts(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    telegram_transcript: TelegramTranscript,
    telegram_update_factory: Any,
    telegram_context_factory: Any,
) -> None:
    day = date(2026, 12, 1)
    # Use a dynamic future date so watch does not immediately expire regardless of wall clock
    watch_day = datetime.now(NY_TZ).date() + timedelta(days=5)

    # First tick: sold-out/all-taken payload -> 0 qualifying seats
    sold_out_rec = make_raw_amc_payload(
        archetype="small_recliner",
        prefer_fixture=False,
        showtime_id="watch-st-1",
        sold_seats=[(r, c) for r in range(9) for c in range(18)],
    )
    open_rec = make_raw_amc_payload(
        archetype="small_recliner",
        prefer_fixture=True,
        showtime_id="watch-st-1",
    )
    open_day_rec = make_raw_amc_payload(
        archetype="small_recliner",
        prefer_fixture=True,
        showtime_id="day-st-1",
    )
    cand_watch = make_showtime_candidate(
        showtime_id="watch-st-1",
        theater_slug="amc-84th-street-6",
        starts_at_utc=datetime(
            watch_day.year, watch_day.month, watch_day.day, 19, 0, tzinfo=NY_TZ
        ).astimezone(timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )
    cand_day = make_showtime_candidate(
        showtime_id="day-st-1",
        theater_slug="amc-84th-street-6",
        starts_at_utc=datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc),
        formats=[FormatEnum.LASER],
        seating=[SeatingEnum.RECLINER],
    )

    bot, _, fetcher = _build_fixture_bot(
        isolated_settings,
        cache_store,
        fake_showtime_provider,
        fake_seatmap_fetcher,
        showtimes_map={
            ("amc-84th-street-6", day): [cand_day],
            ("amc-84th-street-6", watch_day): [cand_watch],
        },
        seatmaps_map={
            "day-st-1": open_day_rec,
            "watch-st-1": ScriptedSequence([sold_out_rec, open_rec, open_rec], repeat_last=True),
        },
    )

    uid = isolated_settings.allowed_telegram_user_id
    assert uid is not None
    shared_ctx = telegram_context_factory()

    # Interactive /find with no args -> prompt -> text reply
    upd_empty = telegram_update_factory(uid, text="/find")
    ctx_empty = telegram_context_factory(
        update=upd_empty,
        bot_data=shared_ctx.bot_data,
        chat_data=shared_ctx.chat_data,
        user_data=shared_ctx.user_data,
    )
    await bot.find_command(upd_empty, ctx_empty)
    assert shared_ctx.user_data.get("awaiting_find") is True

    upd_text = telegram_update_factory(
        uid, text="Dune --date 2026-12-01 --theater amc-84th-street-6 --party 2 --min-score 75"
    )
    await bot.text_handler(
        upd_text,
        telegram_context_factory(
            update=upd_text,
            bot_data=shared_ctx.bot_data,
            chat_data=shared_ctx.chat_data,
            user_data=shared_ctx.user_data,
        ),
    )
    assert "awaiting_find" not in shared_ctx.user_data
    assert "AMC 84th Street 6" in telegram_transcript.last_message().text

    # /watch schedules repeating job in FakeJobQueue
    upd_watch = telegram_update_factory(
        uid,
        text=f"/watch Dune --date {watch_day.isoformat()} --theater amc-84th-street-6 --party 2 --min-score 75 --interval 10",
    )
    ctx_watch = telegram_context_factory(
        update=upd_watch,
        bot_data=shared_ctx.bot_data,
        chat_data=shared_ctx.chat_data,
        user_data=shared_ctx.user_data,
    )
    await bot.watch_command(upd_watch, ctx_watch)
    assert len(ctx_watch.job_queue.jobs) == 1
    assert "Watching" in telegram_transcript.last_message().text
    _assert_valid_telegram_message(
        telegram_transcript.last_message().text,
        telegram_transcript.last_message().reply_markup,
    )

    # Tick 1: sold-out -> silent (0 bot_messages)
    await ctx_watch.job_queue.run_all_once()
    assert telegram_transcript.bot_messages == []

    # Tick 2: seats open up -> sends Seat Watch Alert!
    await ctx_watch.job_queue.run_all_once()
    assert len(telegram_transcript.bot_messages) == 1
    alert = telegram_transcript.bot_messages[0]
    assert "Seat Watch Alert" in alert.text
    assert "AMC 84th Street 6" in alert.text
    _assert_valid_telegram_message(alert.text, alert.reply_markup)

    # Tick 3: unchanged seats -> silent (still 1 alert)
    await ctx_watch.job_queue.run_all_once()
    assert len(telegram_transcript.bot_messages) == 1

    # /watches & /unwatch
    upd_list = telegram_update_factory(uid, text="/watches")
    await bot.watches_command(
        upd_list,
        telegram_context_factory(update=upd_list, chat_data=shared_ctx.chat_data),
    )
    assert "Active Seat Watches" in telegram_transcript.last_message().text

    stop_btn = next(
        b for b in flatten_buttons(alert.reply_markup) if "Stop Watch" in b["text"]
    )
    cb_stop = telegram_update_factory(uid, callback_data=stop_btn["callback_data"], message_id=alert.message_id)
    ctx_stop = telegram_context_factory(update=cb_stop, chat_data=shared_ctx.chat_data)
    # Mirror job into ctx_stop.job_queue so callback removes it
    ctx_stop.job_queue.jobs.extend(ctx_watch.job_queue.jobs)
    await bot.callback_handler(cb_stop, ctx_stop)
    assert ctx_watch.job_queue.jobs[0].removed is True
    assert shared_ctx.chat_data.get("watches", {}) == {}


async def test_bot_watch_detects_sold_out_flip_with_fresh_showtimes(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    telegram_transcript: TelegramTranscript,
    telegram_update_factory: Any,
    telegram_context_factory: Any,
) -> None:
    watch_day = date(2026, 12, 17)
    sold_out_cand = make_showtime_candidate(
        showtime_id="dune-imax-1",
        movie_title="Dune: Part Three",
        movie_slug="dune-part-three-99999",
        theater_slug="amc-lincoln-square-13",
        starts_at_utc=datetime(2026, 12, 18, 0, 30, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX_70MM, FormatEnum.IMAX],
        seating=[SeatingEnum.CLUB_ROCKER, SeatingEnum.RESERVED],
        is_sold_out=True,
    )
    open_cand = sold_out_cand.model_copy(update={"is_sold_out": False})
    p_rec = make_raw_amc_payload(
        archetype="small_recliner",
        prefer_fixture=True,
        showtime_id="dune-imax-1",
        theatre_slug="amc-lincoln-square-13",
    )

    bot, provider, _ = _build_fixture_bot(
        isolated_settings,
        cache_store,
        fake_showtime_provider,
        fake_seatmap_fetcher,
        showtimes_map={
            ("amc-lincoln-square-13", watch_day): ScriptedSequence(
                [[sold_out_cand], [open_cand]],
                repeat_last=True,
            )
        },
        seatmaps_map={"dune-imax-1": p_rec},
    )

    uid = isolated_settings.allowed_telegram_user_id
    assert uid is not None
    upd = telegram_update_factory(
        uid,
        text=(
            '/watch "Dune: Part Three" start=2026-12-17 end=2026-12-17 '
            'theater=amc-lincoln-square-13 format=imax min=0 '
            'fresh_showtimes=true interval=15'
        ),
    )
    ctx = telegram_context_factory(update=upd)
    await bot.watch_command(upd, ctx)

    # Tick 1: is_sold_out=True in Stage 2 -> 0 alerts
    await ctx.job_queue.run_all_once()
    assert telegram_transcript.bot_messages == []
    assert len(provider.call_log) == 1

    # Tick 2: fresh_showtimes=true bypasses 30m Stage 2 cache, sees is_sold_out=False -> alerts!
    await ctx.job_queue.run_all_once()
    assert len(provider.call_log) == 2
    assert len(telegram_transcript.bot_messages) == 1
    assert "Dune: Part Three" in telegram_transcript.bot_messages[0].text
    assert "Seat Watch Alert" in telegram_transcript.bot_messages[0].text


async def test_bot_serializes_concurrent_searches_and_reports_driver_crash(
    isolated_settings: Settings,
    cache_store: CacheStore,
    fake_showtime_provider: Any,
    fake_seatmap_fetcher: Any,
    telegram_transcript: TelegramTranscript,
    telegram_update_factory: Any,
    telegram_context_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch_day = date(2026, 12, 17)
    cand = make_showtime_candidate(
        showtime_id="dune-imax-1",
        movie_title="Dune: Part Three",
        movie_slug="dune-part-three-99999",
        theater_slug="amc-lincoln-square-13",
        starts_at_utc=datetime(2026, 12, 18, 0, 30, tzinfo=timezone.utc),
        formats=[FormatEnum.IMAX],
        seating=[SeatingEnum.CLUB_ROCKER, SeatingEnum.RESERVED],
        is_sold_out=False,
    )
    p_rec = make_raw_amc_payload(
        archetype="small_recliner",
        prefer_fixture=True,
        showtime_id="dune-imax-1",
        theatre_slug="amc-lincoln-square-13",
    )
    bot, _, _ = _build_fixture_bot(
        isolated_settings,
        cache_store,
        fake_showtime_provider,
        fake_seatmap_fetcher,
        showtimes_map={("amc-lincoln-square-13", watch_day): [cand]},
        seatmaps_map={"dune-imax-1": p_rec},
    )

    entered_first = asyncio.Event()
    release_first = asyncio.Event()
    active_runs = 0
    max_concurrent_runs = 0
    orig_orch = bot._get_orchestrator()
    orig_run_search = orig_orch.run_search
    call_idx = 0

    async def _serialized_run_search(query: Any, **kwargs: Any):
        nonlocal active_runs, max_concurrent_runs, call_idx
        call_idx += 1
        my_call = call_idx
        active_runs += 1
        max_concurrent_runs = max(max_concurrent_runs, active_runs)
        try:
            if my_call == 1:
                entered_first.set()
                await release_first.wait()
            if my_call == 3:
                raise Exception("Connection closed while reading from the driver")
            async for ev in orig_run_search(query, **kwargs):
                yield ev
        finally:
            active_runs -= 1

    monkeypatch.setattr(orig_orch, "run_search", _serialized_run_search)

    uid = isolated_settings.allowed_telegram_user_id
    assert uid is not None
    upd1 = telegram_update_factory(
        uid,
        text='/find "Dune: Part Three" start=2026-12-17 end=2026-12-17 theater=amc-lincoln-square-13 min=0',
    )
    upd2 = telegram_update_factory(
        uid,
        text='/find "Dune: Part Three" start=2026-12-17 end=2026-12-17 theater=amc-lincoln-square-13 min=0',
    )
    ctx1 = telegram_context_factory(update=upd1)
    ctx2 = telegram_context_factory(update=upd2)

    t1 = asyncio.create_task(bot.find_command(upd1, ctx1))
    await entered_first.wait()
    t2 = asyncio.create_task(bot.find_command(upd2, ctx2))
    for _ in range(10):
        if any("queued your search" in text for text in telegram_transcript.all_texts()):
            break
        await asyncio.sleep(0)
    assert any("queued your search" in text for text in telegram_transcript.all_texts())

    release_first.set()
    await asyncio.gather(t1, t2)
    assert max_concurrent_runs == 1

    upd3 = telegram_update_factory(
        uid,
        text='/find "Dune: Part Three" start=2026-12-17 end=2026-12-17 theater=amc-lincoln-square-13 min=0',
    )
    ctx3 = telegram_context_factory(update=upd3)
    await bot.find_command(upd3, ctx3)
    assert any(
        "Search failed" in text
        and "Connection closed while reading from the driver" in text
        for text in telegram_transcript.all_texts()
    )
