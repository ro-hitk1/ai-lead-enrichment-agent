import logging
from typing import Optional

from playwright.async_api import (
    Browser as PlaywrightBrowser,
    Error as PlaywrightError,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)


_logger = logging.getLogger(__name__)


class BrowserError(RuntimeError):
    """Base exception for browser automation failures."""


class BrowserLaunchError(BrowserError):
    """Raised when Chromium cannot be launched."""


class BrowserNavigationError(BrowserError):
    """Raised when a page cannot be navigated or read."""


class BrowserTimeoutError(BrowserNavigationError):
    """Raised when page navigation exceeds the configured timeout."""


class BrowserHTTPStatusError(BrowserNavigationError):
    """Raised when a page responds with an unsuccessful HTTP status."""

    def __init__(self, url: str, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Received HTTP {status_code} while loading {url!r}.")


class BrowserAutomation:
    """Reusable asynchronous Chromium browser for fetching rendered pages."""

    def __init__(self, timeout_ms: int = 30_000, headless: bool = True) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be greater than zero.")

        self.timeout_ms = timeout_ms
        self.headless = headless
        self._browser: Optional[PlaywrightBrowser] = None
        self._playwright: Optional[Playwright] = None

    async def __aenter__(self) -> "BrowserAutomation":
        if self._browser is not None:
            raise BrowserError("BrowserAutomation is already running.")

        playwright = await async_playwright().start()
        try:
            self._browser = await playwright.chromium.launch(headless=self.headless)
        except PlaywrightError as exc:
            await playwright.stop()
            raise BrowserLaunchError(f"Could not launch Chromium: {exc}") from exc

        self._playwright = playwright
        return self

    async def __aexit__(
        self, _exc_type: object, _exc_value: object, _traceback: object
    ) -> None:
        await self.close()

    async def fetch(self, url: str) -> tuple[str, str]:
        """Return rendered page HTML and its final URL after navigation."""
        if self._browser is None:
            raise BrowserError("Use BrowserAutomation in an 'async with' block before fetching.")

        try:
            context = await self._browser.new_context()
        except PlaywrightError as exc:
            raise BrowserError(f"Could not create a browser context: {exc}") from exc

        try:
            page = await context.new_page()
            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=self.timeout_ms,
            )
            if response is None:
                raise BrowserNavigationError(
                    f"No HTTP response was received while loading {url!r}."
                )
            if response.status >= 400:
                raise BrowserHTTPStatusError(url, response.status)

            try:
                await page.wait_for_function(
                    "() => document.body && document.body.innerText.trim().length >= 40",
                    timeout=min(self.timeout_ms, 3_000),
                )
            except PlaywrightTimeoutError:
                _logger.debug(
                    "No substantial body text appeared at %s; continuing with current DOM.",
                    url,
                )

            try:
                await page.wait_for_load_state(
                    "networkidle",
                    timeout=min(self.timeout_ms, 5_000),
                )
            except PlaywrightTimeoutError:
                _logger.warning(
                    "Network did not become idle at %s; returning rendered DOM.",
                    url,
                )
            html = await page.content()
            return html, page.url
        except PlaywrightTimeoutError as exc:
            raise BrowserTimeoutError(
                f"Timed out after {self.timeout_ms} ms while loading {url!r}."
            ) from exc
        except PlaywrightError as exc:
            raise BrowserNavigationError(f"Could not load {url!r}: {exc}") from exc
        finally:
            await context.close()

    async def fetch_text(self, url: str) -> tuple[str, str]:
        """Fetch a text resource such as robots.txt or a sitemap without rendering it."""
        if self._browser is None:
            raise BrowserError("Use BrowserAutomation in an 'async with' block before fetching.")

        try:
            context = await self._browser.new_context()
        except PlaywrightError as exc:
            raise BrowserError(f"Could not create a browser context: {exc}") from exc

        try:
            response = await context.request.get(url, timeout=self.timeout_ms)
            if response.status >= 400:
                raise BrowserHTTPStatusError(url, response.status)
            return await response.text(), response.url
        except PlaywrightTimeoutError as exc:
            raise BrowserTimeoutError(
                f"Timed out after {self.timeout_ms} ms while fetching {url!r}."
            ) from exc
        except PlaywrightError as exc:
            raise BrowserNavigationError(f"Could not fetch {url!r}: {exc}") from exc
        finally:
            await context.close()

    async def close(self) -> None:
        """Close Chromium and its Playwright driver; safe to call more than once."""
        browser = self._browser
        self._browser = None
        playwright = self._playwright
        self._playwright = None

        try:
            if browser is not None:
                await browser.close()
        finally:
            if playwright is not None:
                await playwright.stop()