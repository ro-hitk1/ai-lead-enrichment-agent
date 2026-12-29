import heapq
import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.robotparser import RobotFileParser
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

import trafilatura
from bs4 import BeautifulSoup

from app.browser import BrowserAutomation, BrowserError, BrowserHTTPStatusError


_logger = logging.getLogger(__name__)
_PRIORITY_TERMS = (
    "about",
    "pricing",
    "company",
    "product",
    "solution",
    "team",
    "leadership",
    "contact",
)
_CHALLENGE_TEXT_MARKERS = (
    "verify you are human",
    "checking your browser before accessing",
    "checking if the site connection is secure",
    "enable javascript and cookies to continue",
    "confirm you are not a robot",
    "unusual traffic from your computer network",
    "automated requests from your computer network",
)
_CAPTCHA_INSTRUCTION = re.compile(
    r"\b(?:complete|solve|verify|pass)\s+(?:the\s+)?captcha\b"
    r"|\bcaptcha\s+(?:verification|required|challenge)\b",
    re.IGNORECASE,
)
_IGNORED_EXTENSIONS = {
    ".css",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".json",
    ".pdf",
    ".png",
    ".svg",
    ".zip",
}
_EXCLUDED_PATH_SEGMENTS = {
    "auth",
    "dashboard",
    "login",
    "register",
    "sign-in",
    "sign-up",
    "signup",
}
_LOW_VALUE_SITEMAP_PATH_SEGMENTS = {"blog", "changelog", "collection"}
_PRICING_ALIASES = {
    "billing",
    "plan",
    "plans",
    "price",
    "prices",
    "subscription",
    "subscriptions",
}
_MAX_SITEMAP_DOCUMENTS = 5
_MAX_SITEMAP_URLS = 2_000


@dataclass(frozen=True)
class CrawledPage:
    """Clean, source-addressable content extracted from one website page."""

    url: str
    title: str
    text: str


@dataclass
class CrawlResult:
    """Pages collected for a company and any page-level errors encountered."""

    pages: list[CrawledPage] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class WebsiteCrawler:
    """Discover and extract a bounded set of relevant company website pages."""

    def __init__(self, max_pages: int = 10, timeout_ms: int = 20_000) -> None:
        if max_pages <= 0:
            raise ValueError("max_pages must be greater than zero.")
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be greater than zero.")

        self.max_pages = max_pages
        self.timeout_ms = timeout_ms

    async def crawl(self, website_url: str) -> CrawlResult:
        """Crawl a company website and return extracted pages and page errors."""
        start_url = _normalize_url(website_url)
        company_domain = _company_domain(start_url)
        result = CrawlResult()
        queue: list[tuple[int, int, str]] = [(-1, 0, start_url)]
        scheduled = {start_url}
        visited: set[str] = set()
        processed: set[str] = set()
        page_urls: set[str] = set()
        sequence = 1
        attempted = 0

        async with BrowserAutomation(timeout_ms=self.timeout_ms) as browser:
            robots, sitemap_urls = await _discover_sitemap_pages(
                browser,
                start_url,
                company_domain,
            )
            if not robots.can_fetch("*", start_url):
                result.errors.append(
                    f"{start_url}: crawling is disallowed by robots.txt."
                )
                return result

            for sitemap_url in sitemap_urls:
                if sitemap_url in scheduled:
                    continue
                scheduled.add(sitemap_url)
                heapq.heappush(
                    queue,
                    (_link_priority(sitemap_url), sequence, sitemap_url),
                )
                sequence += 1

            while queue and attempted < self.max_pages:
                _, _, requested_url = heapq.heappop(queue)
                if requested_url in visited or requested_url in processed:
                    continue

                visited.add(requested_url)
                attempted += 1
                try:
                    html, final_url = await browser.fetch(requested_url)
                except BrowserError as exc:
                    result.errors.append(f"{requested_url}: {exc}")
                    continue

                challenge = _bot_challenge_reason(html)
                if challenge is not None:
                    result.errors.append(f"{requested_url}: {challenge}")
                    continue

                normalized_final_url = _canonicalize_url(final_url)
                if normalized_final_url is None or not _is_internal(
                    normalized_final_url, company_domain
                ):
                    result.errors.append(
                        f"{requested_url}: navigation ended outside the company domain."
                    )
                    continue

                processed.add(requested_url)
                processed.add(normalized_final_url)
                page, links = _extract_page(html, normalized_final_url)
                if page.url not in page_urls:
                    result.pages.append(page)
                    page_urls.add(page.url)

                for link, anchor_text in links:
                    if not _is_internal(link, company_domain):
                        continue
                    if _is_excluded_page(link):
                        continue
                    if not robots.can_fetch("*", link):
                        continue
                    if link in scheduled or link in visited or link in processed:
                        continue
                    if _is_unnecessary_resource(link):
                        continue

                    scheduled.add(link)
                    heapq.heappush(
                        queue,
                        (_link_priority(link, anchor_text), sequence, link),
                    )
                    sequence += 1

        return result


def _normalize_url(url: str) -> str:
    candidate = url.strip()
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    normalized = _canonicalize_url(candidate)
    if normalized is None:
        raise ValueError(f"Expected a valid HTTP or HTTPS website URL, got {url!r}.")
    return normalized


def _canonicalize_url(url: str) -> Optional[str]:
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if (
        scheme not in {"http", "https"}
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None

    hostname = hostname.lower().rstrip(".")
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    if port is not None and not (
        (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    ):
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname

    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def _company_domain(url: str) -> str:
    hostname = urlsplit(url).hostname or ""
    return hostname.lower().removeprefix("www.")


async def _discover_sitemap_pages(
    browser: BrowserAutomation,
    start_url: str,
    company_domain: str,
) -> tuple[RobotFileParser, list[str]]:
    origin = urlsplit(start_url)
    robots_url = urlunsplit((origin.scheme, origin.netloc, "/robots.txt", "", ""))
    robots = RobotFileParser(robots_url)
    robots.parse([])
    sitemap_seeds: list[str] = []

    try:
        robots_text, _ = await browser.fetch_text(robots_url)
        robots.parse(robots_text.splitlines())
        sitemap_seeds = robots.site_maps() or []
    except BrowserHTTPStatusError as exc:
        if exc.status_code != 404:
            _logger.warning("Could not read %s: %s", robots_url, exc)
    except BrowserError as exc:
        _logger.warning("Could not read %s: %s", robots_url, exc)

    if not sitemap_seeds:
        sitemap_seeds = [urljoin(robots_url, "sitemap.xml")]

    pending_sitemaps = list(sitemap_seeds)
    visited_sitemaps: set[str] = set()
    discovered_pages: list[str] = []

    while pending_sitemaps and len(visited_sitemaps) < _MAX_SITEMAP_DOCUMENTS:
        sitemap_url = _canonicalize_url(pending_sitemaps.pop(0))
        if (
            sitemap_url is None
            or sitemap_url in visited_sitemaps
            or not _is_internal(sitemap_url, company_domain)
            or not robots.can_fetch("*", sitemap_url)
        ):
            continue
        visited_sitemaps.add(sitemap_url)

        try:
            sitemap_text, final_url = await browser.fetch_text(sitemap_url)
        except BrowserHTTPStatusError as exc:
            if exc.status_code != 404:
                _logger.warning("Could not read sitemap %s: %s", sitemap_url, exc)
            continue
        except BrowserError as exc:
            _logger.warning("Could not read sitemap %s: %s", sitemap_url, exc)
            continue

        if not _is_internal(final_url, company_domain):
            _logger.warning(
                "Ignoring sitemap redirected outside the company domain: %s",
                final_url,
            )
            continue
        try:
            root = ElementTree.fromstring(sitemap_text)
        except ElementTree.ParseError as exc:
            _logger.warning("Ignoring malformed sitemap %s: %s", sitemap_url, exc)
            continue

        document_type = root.tag.rsplit("}", maxsplit=1)[-1].casefold()
        locations = [
            element.text.strip()
            for element in root.iter()
            if element.tag.rsplit("}", maxsplit=1)[-1].casefold() == "loc"
            and element.text
            and element.text.strip()
        ]
        if document_type == "sitemapindex":
            pending_sitemaps.extend(locations)
            continue
        if document_type != "urlset":
            _logger.warning("Ignoring unsupported sitemap document %s", sitemap_url)
            continue

        for location in locations:
            page_url = _canonicalize_url(location)
            if (
                page_url is None
                or not _is_internal(page_url, company_domain)
                or _is_excluded_page(page_url)
                or _has_low_value_sitemap_path(page_url)
                or _is_unnecessary_resource(page_url)
                or not robots.can_fetch("*", page_url)
            ):
                continue
            discovered_pages.append(page_url)
            if len(discovered_pages) >= _MAX_SITEMAP_URLS:
                return robots, list(dict.fromkeys(discovered_pages))

    return robots, list(dict.fromkeys(discovered_pages))


def _is_internal(url: str, company_domain: str) -> bool:
    hostname = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    return hostname == company_domain or hostname.endswith(f".{company_domain}")


def _is_unnecessary_resource(url: str) -> bool:
    path = urlsplit(url).path.lower()
    return any(path.endswith(extension) for extension in _IGNORED_EXTENSIONS)


def _is_excluded_page(url: str) -> bool:
    path_segments = {
        unquote(segment).casefold()
        for segment in urlsplit(url).path.split("/")
        if segment
    }
    return bool(path_segments & _EXCLUDED_PATH_SEGMENTS)


def _has_low_value_sitemap_path(url: str) -> bool:
    path_segments = {
        unquote(segment).casefold()
        for segment in urlsplit(url).path.split("/")
        if segment
    }
    return bool(path_segments & _LOW_VALUE_SITEMAP_PATH_SEGMENTS)


def _link_priority(url: str, anchor_text: str = "") -> int:
    path = unquote(urlsplit(url).path).lower()
    path_terms = set(filter(None, re.split(r"[/_\-\s]+", path)))
    anchor_terms = set(re.findall(r"[a-z0-9]+", anchor_text.casefold()))
    terms = path_terms | anchor_terms
    if "next" in anchor_terms:
        return len(_PRIORITY_TERMS) - 1
    for priority, term in enumerate(_PRIORITY_TERMS):
        if term in terms or f"{term}s" in terms:
            return priority
        if term == "pricing" and terms & _PRICING_ALIASES:
            return priority
    return len(_PRIORITY_TERMS)


def _bot_challenge_reason(html: str) -> Optional[str]:
    """Identify common anti-bot interstitials without treating vendor mentions as blockers."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for element in soup(["script", "style", "noscript"]):
        element.decompose()
    visible_text = " ".join(soup.stripped_strings)
    searchable_text = f"{title} {visible_text}".casefold()

    for marker in _CHALLENGE_TEXT_MARKERS:
        if marker in searchable_text:
            return f"bot challenge detected ({marker})."

    raw_html = html.casefold()
    if "cf-chl-" in raw_html or "challenge-platform" in raw_html:
        return "bot challenge detected (Cloudflare challenge marker)."
    if "just a moment" in title.casefold() and "cloudflare" in raw_html:
        return "bot challenge detected (Cloudflare interstitial)."
    if _CAPTCHA_INSTRUCTION.search(visible_text):
        return "CAPTCHA challenge detected."
    return None


def _extract_page(html: str, url: str) -> tuple[CrawledPage, list[tuple[str, str]]]:
    soup = BeautifulSoup(html, "html.parser")
    title_element = soup.title
    title = title_element.get_text(" ", strip=True) if title_element else ""
    if not title:
        heading = soup.find("h1")
        title = heading.get_text(" ", strip=True) if heading else ""

    links: list[tuple[str, str]] = []
    for anchor in soup.select('a[href], link[rel~="next"][href]'):
        href = anchor.get("href")
        if not isinstance(href, str) or not href.strip():
            continue
        normalized_link = _canonicalize_url(urljoin(url, href.strip()))
        if normalized_link is not None:
            anchor_text = anchor.get_text(" ", strip=True)
            relation = anchor.get("rel", [])
            if isinstance(relation, str):
                relation = relation.split()
            elif not isinstance(relation, list):
                relation = []
            if "next" in relation:
                anchor_text = f"next {anchor_text}".strip()
            links.append((normalized_link, anchor_text))

    for element in soup(
        ["script", "style", "noscript", "nav", "footer", "aside", "form", "button", "svg", "iframe"]
    ):
        element.decompose()
    for element in soup.select(
        '[aria-hidden="true"], [role="navigation"], [role="banner"], [role="contentinfo"]'
    ):
        element.decompose()

    text = trafilatura.extract(
        str(soup),
        include_comments=False,
        include_tables=True,
        favor_precision=True,
    )
    if not text:
        text = soup.get_text("\n", strip=True)
    clean_text = "\n".join(line.strip() for line in text.splitlines() if line.strip())

    return CrawledPage(url=url, title=title, text=clean_text), links