from __future__ import annotations

import asyncio
import hashlib
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from src.config import Settings

DEFAULT_CHROME_MAJOR = "158"
STEALTH_INIT_SCRIPT = "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
_SINGLETON_ARTIFACTS = ("SingletonLock", "SingletonSocket", "SingletonCookie")
_ALLOWED_PROXY_SCHEMES = frozenset({"http", "https", "socks4", "socks5"})
_MACOS_CHROME_PLIST = Path("/Applications/Google Chrome.app/Contents/Info.plist")
_MACOS_CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
_DRIVER_DISCONNECT_TOKENS = (
    "connection closed while reading from the driver",
    "pipe closed by peer",
    "broken pipe",
    "target page, context or browser has been closed",
    "browser has been closed",
)


def is_driver_disconnect_error(exc: BaseException) -> bool:
    """Return True if exc (or its cause chain) indicates Playwright's driver/browser closed."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (BrokenPipeError, EOFError)):
            return True
        msg = str(cur).lower()
        if any(token in msg for token in _DRIVER_DISCONNECT_TOKENS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def ensure_local_profile_dir(profile_dir: Path, cache_dir: Path | None = None) -> Path:
    """Keep Chrome's active user-data-dir outside CloudStorage to avoid FileProvider crashes."""
    resolved = profile_dir.expanduser().resolve()
    if "CloudStorage" not in resolved.parts and "CloudStorage" not in str(resolved):
        return resolved

    candidates: list[Path] = []
    if cache_dir is not None:
        candidates.append(cache_dir)
    else:
        candidates.append(Path.home() / "Library" / "Caches" / "nyc-amc-finder" / "browser_profile")
        candidates.append(Path(tempfile.gettempdir()) / "nyc-amc-finder" / "browser_profile")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return resolved


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _is_node_executable_healthy(node_path: Path) -> bool:
    if not node_path.is_file():
        return False
    try:
        res = subprocess.run(
            [str(node_path), "-v"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def ensure_local_playwright_node(
    driver_node: Path | None = None,
    cache_dir: Path | None = None,
    *,
    force_check: bool = False,
) -> Path | None:
    """Stage Playwright's driver/node outside CloudStorage if macOS FileProvider kills execution."""
    if driver_node is None:
        import playwright as pw_pkg

        driver_node = Path(pw_pkg.__file__).resolve().parent / "driver" / "node"

    if not driver_node.is_file():
        return None

    in_cloud_storage = "CloudStorage" in driver_node.parts or "CloudStorage" in str(driver_node)
    if not in_cloud_storage and not force_check:
        return None
    if not in_cloud_storage and _is_node_executable_healthy(driver_node):
        return None

    candidates: list[Path] = []
    if cache_dir is not None:
        candidates.append(cache_dir)
    else:
        candidates.append(Path.home() / "Library" / "Caches" / "nyc-amc-finder")
        candidates.append(Path(tempfile.gettempdir()) / "nyc-amc-finder")

    src_size = driver_node.stat().st_size
    src_hash: str | None = None

    for target_dir in candidates:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            staged = target_dir / "playwright-node"
            if staged.is_file() and os.access(staged, os.X_OK):
                staged_stat = staged.stat()
                if staged_stat.st_size == src_size:
                    return staged

            if src_hash is None:
                src_hash = _file_sha256(driver_node)

            fd, tmp_name = tempfile.mkstemp(prefix=".pw-node-", dir=str(target_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as dst_fh, driver_node.open("rb") as src_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
                os.chmod(tmp_path, 0o755)
                if sys.platform == "darwin":
                    try:
                        subprocess.run(
                            ["xattr", "-c", str(tmp_path)],
                            capture_output=True,
                            timeout=2,
                            check=False,
                        )
                    except OSError:
                        pass
                os.replace(tmp_path, staged)
                os.chmod(staged, 0o755)
                return staged
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
        except OSError:
            continue
    return None


def parse_proxy_url(proxy_url: str | None) -> dict[str, str] | None:
    """Parse PROXY_URL into Playwright ProxySettings without leaking credentials in errors."""
    if proxy_url is None:
        return None
    raw = proxy_url.strip()
    if not raw:
        return None

    normalized = raw if "://" in raw else f"http://{raw}"
    try:
        parsed = urlsplit(normalized)
    except ValueError:
        raise ValueError("Invalid proxy_url") from None

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_PROXY_SCHEMES or not parsed.hostname:
        raise ValueError("Invalid proxy_url")

    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid proxy_url") from None

    host = parsed.hostname
    host_part = f"[{host}]" if ":" in host else host
    server = f"{scheme}://{host_part}"
    if port is not None:
        server = f"{server}:{port}"

    settings: dict[str, str] = {"server": server}
    if parsed.username is not None:
        settings["username"] = unquote(parsed.username)
    if parsed.password is not None:
        settings["password"] = unquote(parsed.password)
    return settings


def cleanup_stale_singleton_locks(profile_dir: Path) -> list[Path]:
    """Remove Chromium Singleton* locks (including broken POSIX symlinks)."""
    removed: list[Path] = []
    for name in _SINGLETON_ARTIFACTS:
        artifact = profile_dir / name
        if artifact.is_symlink() or artifact.exists():
            try:
                artifact.unlink()
                removed.append(artifact)
            except OSError:
                pass
    return removed


def extract_chrome_major_version(version: str | None) -> str | None:
    if not version:
        return None
    match = re.search(r"(\d+)", str(version))
    return match.group(1) if match else None


def build_chrome_user_agent(major_version: str, *, platform: str | None = None) -> str:
    plat = platform or sys.platform
    if plat == "darwin":
        os_token = "Macintosh; Intel Mac OS X 10_15_7"
    elif plat.startswith("win"):
        os_token = "Windows NT 10.0; Win64; x64"
    else:
        os_token = "X11; Linux x86_64"
    return (
        f"Mozilla/5.0 ({os_token}) AppleWebKit/537.36 "
        f"(KHTML, like Gecko) Chrome/{major_version}.0.0.0 Safari/537.36"
    )


def _probe_binary_version(binary: Path | str) -> str | None:
    try:
        res = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    output = (res.stdout or res.stderr or "").strip()
    return output or None


def detect_installed_chrome_version(
    *,
    channel: str | None = "chrome",
    executable_path: Path | str | None = None,
) -> str | None:
    if executable_path is not None:
        ver = _probe_binary_version(executable_path)
        if ver:
            return ver

    if sys.platform == "darwin" and channel in ("chrome", None):
        if _MACOS_CHROME_PLIST.is_file():
            try:
                with _MACOS_CHROME_PLIST.open("rb") as fh:
                    plist_data = plistlib.load(fh)
                ver = plist_data.get("CFBundleShortVersionString")
                if isinstance(ver, str) and ver.strip():
                    return ver.strip()
            except (OSError, plistlib.InvalidFileException):
                pass
        if _MACOS_CHROME_BIN.is_file():
            ver = _probe_binary_version(_MACOS_CHROME_BIN)
            if ver:
                return ver

    for cmd in ("google-chrome", "chromium", "chromium-browser"):
        resolved = shutil.which(cmd)
        if resolved:
            ver = _probe_binary_version(resolved)
            if ver:
                return ver
    return None


class BrowserPool:
    """Persistent stealth Chromium/Chrome context manager conforming to BrowserPoolProtocol."""

    def __init__(
        self,
        profile_dir: Path | str = Path("data/browser_profile"),
        *,
        headless: bool = True,
        headed_fallback: bool = False,
        proxy_url: str | None = None,
        channel: str | None = "chrome",
        executable_path: Path | str | None = None,
        user_agent: str | None = None,
        locale: str = "en-US",
        timezone_id: str = "America/New_York",
        viewport: dict[str, int] | None = None,
        launch_timeout_ms: float = 30_000.0,
        playwright_factory: Callable[[], Any] | None = None,
        version_detector: Callable[[], str | None] | None = None,
    ) -> None:
        self._profile_dir = Path(profile_dir)
        self._base_headless = bool(headless)
        self._headed_fallback = bool(headed_fallback)
        self._using_headed_fallback = False
        self._proxy_settings = parse_proxy_url(proxy_url)
        self._channel = channel
        self._executable_path = Path(executable_path) if executable_path is not None else None
        self._explicit_user_agent = user_agent
        self._locale = locale
        self._timezone_id = timezone_id
        self._viewport = dict(viewport) if viewport is not None else {"width": 1440, "height": 900}
        self._launch_timeout_ms = float(launch_timeout_ms)
        self._playwright_factory = playwright_factory
        self._version_detector = version_detector

        self._lifecycle_lock = asyncio.Lock()
        self._playwright_cm: Any = None
        self._playwright: Any = None
        self._context: Any = None
        self._detected_major: str | None = None
        self._active_user_agent: str | None = user_agent
        self._browser_version: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> BrowserPool:
        kwargs: dict[str, Any] = {
            "profile_dir": settings.browser_profile_dir,
            "headless": settings.headless,
            "proxy_url": settings.proxy_url,
            "timezone_id": settings.timezone,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @property
    def profile_dir(self) -> Path:
        return self._profile_dir

    @property
    def is_headless(self) -> bool:
        return False if self._using_headed_fallback else self._base_headless

    @property
    def is_started(self) -> bool:
        return self._context is not None

    @property
    def user_agent(self) -> str | None:
        return self._active_user_agent

    @property
    def browser_version(self) -> str | None:
        return self._browser_version

    @property
    def headed_fallback(self) -> bool:
        return self._headed_fallback

    def __repr__(self) -> str:
        return (
            f"BrowserPool(profile_dir={str(self._profile_dir)!r}, "
            f"headless={self.is_headless!r}, "
            f"headed_fallback={self._headed_fallback!r}, "
            f"channel={self._channel!r}, "
            f"proxy_configured={self._proxy_settings is not None})"
        )

    async def __aenter__(self) -> BrowserPool:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.close()

    def _detect_initial_major(self) -> str:
        if self._detected_major:
            return self._detected_major
        raw_ver: str | None
        if self._version_detector is not None:
            raw_ver = self._version_detector()
        else:
            raw_ver = detect_installed_chrome_version(
                channel=self._channel,
                executable_path=self._executable_path,
            )
        major = extract_chrome_major_version(raw_ver)
        return major or DEFAULT_CHROME_MAJOR

    def _build_launch_kwargs(self, effective_ua: str) -> dict[str, Any]:
        headless = self.is_headless
        args = ["--disable-blink-features=AutomationControlled"]
        if headless:
            args.insert(0, "--headless=new")

        kwargs: dict[str, Any] = {
            "headless": headless,
            "args": args,
            "user_agent": effective_ua,
            "locale": self._locale,
            "timezone_id": self._timezone_id,
            "viewport": self._viewport,
            "timeout": self._launch_timeout_ms,
        }
        if self._executable_path is not None:
            kwargs["executable_path"] = str(self._executable_path)
        elif self._channel is not None:
            kwargs["channel"] = self._channel
        if self._proxy_settings is not None:
            kwargs["proxy"] = self._proxy_settings
        return kwargs

    def _effective_profile_dir(self) -> Path:
        if self._playwright_factory is not None:
            return self._profile_dir
        return ensure_local_profile_dir(self._profile_dir)

    def _get_driver_transport(self) -> Any | None:
        pw = self._playwright
        if pw is None:
            return None
        try:
            impl = getattr(pw, "_impl_obj", pw)
            conn = getattr(impl, "_connection", None)
            if conn is None:
                return None
            return getattr(conn, "_transport", None)
        except Exception:
            return None

    def _is_driver_alive(self) -> bool:
        if self._playwright is None:
            return False
        transport = self._get_driver_transport()
        if transport is None:
            return True
        if getattr(transport, "_stopped", False):
            return False
        proc = getattr(transport, "_proc", None)
        if proc is not None and getattr(proc, "returncode", None) is not None:
            return False
        out = getattr(transport, "_output", None)
        if out is not None:
            is_closing_fn = getattr(out, "is_closing", None)
            if callable(is_closing_fn) and is_closing_fn():
                return False
            inner_transport = getattr(out, "transport", None)
            inner_closing = getattr(inner_transport, "is_closing", None) if inner_transport is not None else None
            if callable(inner_closing) and inner_closing():
                return False
        on_err = getattr(transport, "on_error_future", None)
        if on_err is not None and getattr(on_err, "done", lambda: False)():
            return False
        return True

    def _is_context_healthy(self) -> bool:
        if self._context is None or not self._is_driver_alive():
            return False
        browser = getattr(self._context, "browser", None)
        is_connected = getattr(browser, "is_connected", None) if browser is not None else None
        if callable(is_connected):
            try:
                if not is_connected():
                    return False
            except Exception:
                return False
        return True

    def _force_kill_driver_process(self) -> None:
        transport = self._get_driver_transport()
        if transport is None:
            return
        proc = getattr(transport, "_proc", None)
        if proc is not None and getattr(proc, "returncode", None) is None:
            try:
                proc.kill()
            except Exception:
                pass

    async def _reset_handles(self, *, close_gracefully: bool = True) -> None:
        driver_alive = close_gracefully and self._is_driver_alive()
        if self._context is not None:
            if driver_alive:
                try:
                    await asyncio.wait_for(self._context.close(), timeout=10.0)
                except Exception:
                    driver_alive = False
            self._context = None

        if self._playwright_cm is not None:
            if driver_alive and self._is_driver_alive():
                try:
                    if hasattr(self._playwright_cm, "__aexit__"):
                        await asyncio.wait_for(
                            self._playwright_cm.__aexit__(None, None, None),
                            timeout=10.0,
                        )
                    elif hasattr(self._playwright_cm, "stop"):
                        await asyncio.wait_for(self._playwright_cm.stop(), timeout=10.0)
                except Exception:
                    self._force_kill_driver_process()
            else:
                self._force_kill_driver_process()
            self._playwright_cm = None
            self._playwright = None
        elif self._playwright is not None:
            stop_fn = getattr(self._playwright, "stop", None)
            if callable(stop_fn) and driver_alive and self._is_driver_alive():
                try:
                    await asyncio.wait_for(stop_fn(), timeout=10.0)
                except Exception:
                    self._force_kill_driver_process()
            else:
                self._force_kill_driver_process()
            self._playwright = None

    async def _launch_context(self) -> None:
        assert self._playwright is not None
        target_profile = self._effective_profile_dir()
        target_profile.mkdir(parents=True, exist_ok=True)
        cleanup_stale_singleton_locks(target_profile)

        initial_major = self._detect_initial_major()
        effective_ua = self._explicit_user_agent or build_chrome_user_agent(initial_major)

        context = await self._playwright.chromium.launch_persistent_context(
            str(target_profile),
            **self._build_launch_kwargs(effective_ua),
        )

        launched_ver = getattr(getattr(context, "browser", None), "version", None)
        if isinstance(launched_ver, str) and launched_ver.strip():
            self._browser_version = launched_ver.strip()
        else:
            self._browser_version = None

        actual_major = extract_chrome_major_version(self._browser_version)
        if (
            self._explicit_user_agent is None
            and actual_major is not None
            and actual_major != initial_major
        ):
            try:
                await context.close()
            except Exception:
                pass
            self._detected_major = actual_major
            effective_ua = build_chrome_user_agent(actual_major)
            context = await self._playwright.chromium.launch_persistent_context(
                str(target_profile),
                **self._build_launch_kwargs(effective_ua),
            )
            re_ver = getattr(getattr(context, "browser", None), "version", None)
            if isinstance(re_ver, str) and re_ver.strip():
                self._browser_version = re_ver.strip()

        self._active_user_agent = effective_ua
        self._context = context
        await context.add_init_script(STEALTH_INIT_SCRIPT)

    async def _ensure_playwright_started(self) -> None:
        if self._playwright is not None:
            return
        if self._playwright_factory is None:
            if not os.environ.get("PLAYWRIGHT_NODEJS_PATH"):
                staged = ensure_local_playwright_node()
                if staged is not None:
                    os.environ["PLAYWRIGHT_NODEJS_PATH"] = str(staged)
            from playwright.async_api import async_playwright

            factory = async_playwright
        else:
            factory = self._playwright_factory

        pw_obj = factory()
        if hasattr(pw_obj, "__aenter__"):
            self._playwright_cm = pw_obj
            self._playwright = await pw_obj.__aenter__()
        elif hasattr(pw_obj, "start"):
            self._playwright_cm = pw_obj
            self._playwright = await pw_obj.start()
        else:
            self._playwright_cm = None
            self._playwright = await pw_obj if asyncio.iscoroutine(pw_obj) else pw_obj

    async def _ensure_healthy_context_locked(self) -> Any:
        if not self._is_context_healthy():
            if self._context is not None or self._playwright is not None:
                await self._reset_handles(close_gracefully=False)
            await self._ensure_playwright_started()
            await self._launch_context()
        assert self._context is not None
        return self._context

    async def start(self) -> None:
        async with self._lifecycle_lock:
            await self._ensure_healthy_context_locked()

    @asynccontextmanager
    async def acquire_page(self) -> AsyncIterator[Any]:
        async with self._lifecycle_lock:
            context = await self._ensure_healthy_context_locked()

        try:
            page = await context.new_page()
        except Exception as exc:
            if not is_driver_disconnect_error(exc):
                raise
            # Recover once from a dead browser/driver by tearing down stale handles and relaunching
            async with self._lifecycle_lock:
                await self._reset_handles(close_gracefully=False)
                context = await self._ensure_healthy_context_locked()
            try:
                page = await context.new_page()
            except Exception:
                async with self._lifecycle_lock:
                    await self._reset_handles(close_gracefully=False)
                raise

        driver_failed = False
        try:
            yield page
        except BaseException as exc:
            if is_driver_disconnect_error(exc):
                driver_failed = True
            raise
        finally:
            if not driver_failed and self._is_driver_alive():
                try:
                    is_closed_fn = getattr(page, "is_closed", None)
                    already_closed = bool(is_closed_fn()) if callable(is_closed_fn) else False
                    if not already_closed:
                        await page.close()
                except Exception as close_exc:
                    if is_driver_disconnect_error(close_exc):
                        driver_failed = True
            if driver_failed or not self._is_context_healthy():
                async with self._lifecycle_lock:
                    await self._reset_handles(close_gracefully=False)

    async def recycle_context(self, *, force_headed: bool | None = None) -> None:
        async with self._lifecycle_lock:
            if force_headed is not None:
                self._using_headed_fallback = bool(force_headed)
            if self._context is not None:
                if self._is_driver_alive():
                    try:
                        await asyncio.wait_for(self._context.close(), timeout=10.0)
                    except Exception:
                        pass
                self._context = None
            if not self._is_driver_alive():
                await self._reset_handles(close_gracefully=False)
                await self._ensure_playwright_started()
            await self._launch_context()

    async def escalate_to_headed(self) -> bool:
        if not self.is_headless or not self._headed_fallback:
            return False
        await self.recycle_context(force_headed=True)
        return True

    async def get_cookies(self, urls: Sequence[str] | None = None) -> list[dict[str, Any]]:
        if self._context is None:
            return []
        if urls is not None:
            return list(await self._context.cookies(list(urls)))
        return list(await self._context.cookies())

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._reset_handles(close_gracefully=True)
