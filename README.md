# NYC AMC Finder

NYC AMC Showtime & Sightline Finder — a CLI (`amc`) and private single-user Telegram bot for discovering NYC AMC showtimes, inspecting seating maps, and ranking seats by sightline quality.

## Features

- **NYC Theater & Showtime Discovery** (`src/discovery/`) — Resolves movie titles, slugs, or numeric AMC IDs across a registry of NYC AMC theaters (`nyc_registry.json`), with format and seating attribute mapping.
- **Seat-Map Ingestion** (`src/ingestion/`) — Playwright-based browser pool and XHR interceptor with rate limiting and schema validation.
- **Sightline Scoring & Ranking** (`src/scoring/`) — Scores auditorium layouts, finds contiguous seat blocks, and ranks showtimes.
- **Caching & Presentation** (`src/app/`) — SQLite-backed caching (`CacheStore`), search orchestration, and Rich CLI / Telegram HTML rendering.
- **Two Interfaces** (`src/interfaces/`):
  - **CLI (`amc`)**: `search`, `view`, `theaters`, `cache-purge`, and `bot`.
  - **Private Telegram Bot**: Single-user bot locked down to `ALLOWED_TELEGRAM_USER_ID`, with inline view/threshold toggles, refresh, and seat-watch actions.

## Requirements

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- Playwright Chromium browser (for live seat-map ingestion)

## Setup

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Install the Playwright browser:

   ```bash
   uv run playwright install chromium
   ```

3. Create a local `.env` (or `.env.txt`) file in the project root. Both are gitignored. Available environment variables:

   | Variable | Required | Description |
   | --- | --- | --- |
   | `TELEGRAM_BOT_TOKEN` | For bot | Telegram Bot API token from `@BotFather`. |
   | `ALLOWED_TELEGRAM_USER_ID` | For bot | Positive integer Telegram user ID allowed to use the bot. |
   | `AMC_API_KEY` | Optional | AMC API key, if used. |
   | `PROXY_URL` | Optional | HTTP/SOCKS proxy URL for requests/browser. |
   | `AMC_HEADLESS` | Optional | Run Playwright headless (`true` by default; `0`/`false`/`no` to disable). |
   | `AMC_DB_PATH` | Optional | SQLite cache path (default: `data/cache.db`). |
   | `AMC_DEAD_LETTER_DIR` | Optional | Dead-letter output directory (default: `data/dead_letter`). |
   | `AMC_BROWSER_PROFILE_DIR` | Optional | Persistent browser profile directory (default: `data/browser_profile`). |
   | `AMC_REGISTRY_PATH` | Optional | Theater registry JSON path (default: `src/discovery/nyc_registry.json`). |

   Environment variables already set in your shell take precedence over `.env`, which takes precedence over `.env.txt`.

## Usage

### CLI

```bash
# Search showtimes and ranked seats for a movie
uv run amc search "Dune" --days 3 --borough manhattan --format imax

# Filter by weekdays, time window, seating, or strict matching
uv run amc search "Dune" --dow fri,sat --window 18:00-22:30 --seating recliner --strict

# List available NYC AMC theaters in the registry
uv run amc theaters

# View cached results
uv run amc view --help

# Purge the SQLite cache
uv run amc cache-purge

# Start the private Telegram bot
uv run amc bot
```

Run `uv run amc <command> --help` for full options on any command.

### Tests

```bash
uv run pytest
```

## Project Structure

```text
src/
├── app/          # Cache store, orchestrator, CLI/Telegram presenter
├── discovery/    # NYC theater registry, movie resolver, showtime fetcher
├── ingestion/    # Playwright browser pool, XHR interceptor, rate governor, schema guard
├── interfaces/   # Typer CLI, query parser, private Telegram bot
├── models/       # Pydantic schemas
├── scoring/      # Matrix builder, sightline scorer, block finder, ranker
└── config.py     # Settings loader (.env.txt -> .env -> environment)
tests/
├── e2e/          # CLI and Telegram bot end-to-end tests
└── fixtures/     # Sample auditorium seat-map fixtures
```
