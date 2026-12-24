from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _clean(val: str | None) -> str | None:
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


def _resolve_path(raw: str | None, default_rel: Path, root: Path) -> Path:
    path = Path(raw).expanduser() if raw else default_rel
    return path.resolve() if path.is_absolute() else (root / path).resolve()


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_dir: Path = PROJECT_ROOT
    telegram_bot_token: str | None = Field(default=None, repr=False)
    allowed_telegram_user_id: int | None = None
    amc_api_key: str | None = Field(default=None, repr=False)
    proxy_url: str | None = Field(default=None, repr=False)

    db_path: Path = Path("data/cache.db")
    dead_letter_dir: Path = Path("data/dead_letter")
    browser_profile_dir: Path = Path("data/browser_profile")
    registry_path: Path = Path("src/discovery/nyc_registry.json")

    headless: bool = True
    timezone: str = "America/New_York"

    def ensure_runtime_dirs(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dead_letter_dir.mkdir(parents=True, exist_ok=True)
        self.browser_profile_dir.mkdir(parents=True, exist_ok=True)


def load_settings(base_dir: Path | str | None = None) -> Settings:
    """Load settings from .env.txt -> .env -> os.environ without mutating os.environ."""
    root = PROJECT_ROOT if base_dir is None else Path(base_dir).expanduser().resolve()

    merged: dict[str, str] = {}
    for filename in (".env.txt", ".env"):
        env_file = root / filename
        if env_file.is_file():
            for key, value in dotenv_values(env_file).items():
                cleaned = _clean(value)
                if cleaned is not None:
                    merged[key] = cleaned

    for key, value in os.environ.items():
        cleaned = _clean(value)
        if cleaned is not None:
            merged[key] = cleaned

    raw_uid = _clean(merged.get("ALLOWED_TELEGRAM_USER_ID"))
    allowed_uid: int | None
    if raw_uid is None:
        allowed_uid = None
    else:
        try:
            allowed_uid = int(raw_uid)
        except ValueError:
            raise ValueError("ALLOWED_TELEGRAM_USER_ID must be a valid integer") from None
        if allowed_uid <= 0:
            raise ValueError("ALLOWED_TELEGRAM_USER_ID must be a positive integer")

    raw_headless = _clean(merged.get("AMC_HEADLESS"))
    headless = True if raw_headless is None else raw_headless.lower() not in {"0", "false", "no"}

    return Settings(
        base_dir=root,
        telegram_bot_token=_clean(merged.get("TELEGRAM_BOT_TOKEN")),
        allowed_telegram_user_id=allowed_uid,
        amc_api_key=_clean(merged.get("AMC_API_KEY")),
        proxy_url=_clean(merged.get("PROXY_URL")),
        db_path=_resolve_path(_clean(merged.get("AMC_DB_PATH")), Path("data/cache.db"), root),
        dead_letter_dir=_resolve_path(
            _clean(merged.get("AMC_DEAD_LETTER_DIR")), Path("data/dead_letter"), root
        ),
        browser_profile_dir=_resolve_path(
            _clean(merged.get("AMC_BROWSER_PROFILE_DIR")), Path("data/browser_profile"), root
        ),
        registry_path=_resolve_path(
            _clean(merged.get("AMC_REGISTRY_PATH")), Path("src/discovery/nyc_registry.json"), root
        ),
        headless=headless,
    )
