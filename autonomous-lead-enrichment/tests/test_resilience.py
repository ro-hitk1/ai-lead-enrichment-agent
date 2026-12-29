import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from requests.exceptions import ConnectionError

from app.browser import (
    BrowserAutomation,
    BrowserHTTPStatusError,
    BrowserNavigationError,
)
from app.cost_tracker import CostTracker, ModelPricing
from app.crawler import (
    WebsiteCrawler,
    _bot_challenge_reason,
    _is_excluded_page,
    _link_priority,
)
from app.extractor import _strict_json_schema
from app.llm import GroqLLM, LLMResponse
from app.search import (
    LeadershipCandidate,
    LeadershipSearch,
    LeadershipSearchResult,
    SearchEvidence,
)
from main import (
    _configured_max_crawl_pages,
    _verify_external_leadership,
    _write_csv_report,
)


class _FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status


class _FakePage:
    def __init__(self, status: int, url: str) -> None:
        self.status = status
        self.url = url
        self.content_waited = False

    async def goto(self, *_args: object, **_kwargs: object) -> _FakeResponse:
        return _FakeResponse(self.status)

    async def wait_for_load_state(self, *_args: object, **_kwargs: object) -> None:
        return None

    async def wait_for_function(self, *_args: object, **_kwargs: object) -> None:
        self.content_waited = True

    async def content(self) -> str:
        return "<html><body>sample</body></html>"


class _FakeContext:
    def __init__(self, page: _FakePage) -> None:
        self.page = page

    async def new_page(self) -> _FakePage:
        return self.page

    async def close(self) -> None:
        return None


class _FakeBrowser:
    def __init__(self, context: _FakeContext) -> None:
        self.context = context

    async def new_context(self) -> _FakeContext:
        return self.context

    async def close(self) -> None:
        return None


class _StubCrawlerBrowser:
    def __init__(
        self,
        html: str,
        status: int = 200,
        pages: Optional[dict[str, str]] = None,
        robots_text: Optional[str] = None,
        sitemap_texts: Optional[dict[str, str]] = None,
    ) -> None:
        self.html = html
        self.status = status
        self.pages = pages or {}
        self.robots_text = robots_text
        self.sitemap_texts = sitemap_texts or {}
        self.visited_urls: list[str] = []

    async def __aenter__(self) -> "_StubCrawlerBrowser":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def fetch(self, url: str) -> tuple[str, str]:
        self.visited_urls.append(url)
        if self.status >= 400:
            raise BrowserNavigationError(
                f"Received HTTP {self.status} while loading {url!r}."
            )
        return self.pages.get(url, self.html), url

    async def fetch_text(self, url: str) -> tuple[str, str]:
        if url.endswith("/robots.txt") and self.robots_text is not None:
            return self.robots_text, url
        if url in self.sitemap_texts:
            return self.sitemap_texts[url], url
        raise BrowserHTTPStatusError(url, 404)


class ResilienceTests(unittest.IsolatedAsyncioTestCase):
    async def test_browser_raises_explicit_error_for_http_404(self) -> None:
        page = _FakePage(404, "https://example.test/missing")
        browser = BrowserAutomation()
        browser._browser = _FakeBrowser(_FakeContext(page))  # type: ignore[assignment]

        with self.assertRaises(BrowserHTTPStatusError) as raised:
            await browser.fetch(page.url)

        self.assertEqual(raised.exception.status_code, 404)
        await browser.close()

    async def test_browser_waits_for_rendered_body_text(self) -> None:
        page = _FakePage(200, "https://example.test/")
        browser = BrowserAutomation()
        browser._browser = _FakeBrowser(_FakeContext(page))  # type: ignore[assignment]

        html, final_url = await browser.fetch(page.url)

        self.assertIn("sample", html)
        self.assertEqual(final_url, page.url)
        self.assertTrue(page.content_waited)
        await browser.close()

    async def test_crawler_records_http_error_and_skips_page(self) -> None:
        fake_browser = _StubCrawlerBrowser("<html><body>Not found</body></html>", 404)
        with patch("app.crawler.BrowserAutomation", return_value=fake_browser):
            result = await WebsiteCrawler(max_pages=1).crawl("https://example.test")

        self.assertEqual(result.pages, [])
        self.assertTrue(any("HTTP 404" in error for error in result.errors))

    async def test_crawler_skips_bot_challenge_page(self) -> None:
        challenge = (
            "<html><head><title>Just a moment...</title></head>"
            "<body>Checking your browser before accessing this site.</body></html>"
        )
        with patch(
            "app.crawler.BrowserAutomation",
            return_value=_StubCrawlerBrowser(challenge),
        ):
            result = await WebsiteCrawler(max_pages=1).crawl("https://example.test")

        self.assertEqual(result.pages, [])
        self.assertTrue(any("bot challenge detected" in error for error in result.errors))

    def test_challenge_detection_avoids_generic_vendor_mentions(self) -> None:
        ordinary_page = (
            "<html><body>Our security platform integrates with Cloudflare. "
            "Contact our team for details.</body></html>"
        )
        captcha_page = "<html><body>Please complete the CAPTCHA to continue.</body></html>"

        self.assertIsNone(_bot_challenge_reason(ordinary_page))
        self.assertIn("CAPTCHA challenge", _bot_challenge_reason(captcha_page) or "")

    def test_crawler_prioritizes_pricing_pages(self) -> None:
        pricing_priority = _link_priority("https://example.test/pricing")
        generic_priority = _link_priority("https://example.test/resources")
        labeled_plan_priority = _link_priority(
            "https://example.test/plans",
            "Pricing and plans",
        )

        self.assertLess(pricing_priority, generic_priority)
        self.assertLess(labeled_plan_priority, generic_priority)
        self.assertLess(
            _link_priority("https://example.test/page/2", "Next"),
            generic_priority,
        )
        self.assertLess(
            pricing_priority,
            _link_priority("https://example.test/products"),
        )

    async def test_crawler_selects_pricing_before_product_when_capped(self) -> None:
        homepage = (
            '<html><body><main><h1>Example</h1>'
            '<a href="/products">Products</a>'
            '<a href="/pricing">Pricing</a>'
            "</main></body></html>"
        )
        fake_browser = _StubCrawlerBrowser(homepage)
        with patch("app.crawler.BrowserAutomation", return_value=fake_browser):
            await WebsiteCrawler(max_pages=2).crawl("https://example.test")

        self.assertEqual(
            fake_browser.visited_urls,
            ["https://example.test/", "https://example.test/pricing"],
        )

    async def test_crawler_discovers_sitemap_urls_and_respects_robots(self) -> None:
        homepage = (
            '<html><body><main><h1>Example</h1>'
            '<a href="/news">News</a>'
            "</main></body></html>"
        )
        sitemap_url = "https://example.test/sitemap.xml"
        sitemap = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<url><loc>https://example.test/news</loc></url>"
            "<url><loc>https://example.test/pricing</loc></url>"
            "<url><loc>https://example.test/blog/pricing-announcement</loc></url>"
            "<url><loc>https://example.test/private/internal</loc></url>"
            "</urlset>"
        )
        page_html = (
            "<html><body><main><h1>Public company information</h1>"
            "<p>Public information page.</p></main></body></html>"
        )
        fake_browser = _StubCrawlerBrowser(
            homepage,
            pages={
                "https://example.test/news": page_html,
                "https://example.test/pricing": page_html,
            },
            robots_text=(
                "User-agent: *\n"
                "Disallow: /private/\n"
                f"Sitemap: {sitemap_url}\n"
            ),
            sitemap_texts={sitemap_url: sitemap},
        )
        with patch("app.crawler.BrowserAutomation", return_value=fake_browser):
            result = await WebsiteCrawler(max_pages=3).crawl(
                "https://example.test"
            )

        self.assertCountEqual(
            fake_browser.visited_urls,
            [
                "https://example.test/",
                "https://example.test/pricing",
                "https://example.test/news",
            ],
        )
        self.assertNotIn(
            "https://example.test/private/internal",
            fake_browser.visited_urls,
        )
        self.assertNotIn(
            "https://example.test/blog/pricing-announcement",
            fake_browser.visited_urls,
        )
        self.assertEqual(len(result.pages), 3)
        self.assertEqual(result.errors, [])

    async def test_anchor_label_prioritizes_plans_page(self) -> None:
        homepage = (
            '<html><body><main><h1>Example</h1>'
            '<a href="/news">News</a>'
            '<a href="/plans">Pricing</a>'
            "</main></body></html>"
        )
        fake_browser = _StubCrawlerBrowser(homepage)
        with patch("app.crawler.BrowserAutomation", return_value=fake_browser):
            await WebsiteCrawler(max_pages=2).crawl("https://example.test")

        self.assertEqual(
            fake_browser.visited_urls,
            ["https://example.test/", "https://example.test/plans"],
        )

    def test_authentication_routes_are_excluded(self) -> None:
        self.assertTrue(_is_excluded_page("https://dashboard.example.test/login"))
        self.assertTrue(_is_excluded_page("https://example.test/register"))
        self.assertFalse(_is_excluded_page("https://example.test/company/about"))

    async def test_crawler_skips_auth_links_without_opening_them(self) -> None:
        homepage = (
            '<html><body><main><h1>Example</h1>'
            '<a href="/company/about">About</a>'
            '<a href="https://dashboard.example.test/login">Login</a>'
            '<a href="/register">Register</a>'
            "</main></body></html>"
        )
        about_url = "https://example.test/company/about"
        about_page = (
            "<html><body><main><h1>About Example</h1>"
            "<p>Example provides business software.</p>"
            "</main></body></html>"
        )
        fake_browser = _StubCrawlerBrowser(
            homepage,
            pages={about_url: about_page},
        )
        with patch("app.crawler.BrowserAutomation", return_value=fake_browser):
            result = await WebsiteCrawler(max_pages=10).crawl(
                "https://example.test"
            )

        self.assertCountEqual(
            fake_browser.visited_urls,
            ["https://example.test/", about_url],
        )
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.pages), 2)

    def test_leadership_uses_strict_json_schema(self) -> None:
        source_url = "https://example.test/about"
        excerpt = "Alice Example is the CEO of Example Company."
        search_evidence = SearchEvidence(
            source_url=source_url,
            title="Alice Example - CEO",
            supporting_text=excerpt,
            source_type="company_website",
            result_type="leadership",
            score=0.9,
        )
        discovery = LeadershipSearchResult(
            company_name="Example Company",
            website="https://example.test",
            candidates=[
                LeadershipCandidate(
                    name="Alice Example",
                    role="CEO",
                    evidence=[search_evidence],
                )
            ],
        )
        content = json.dumps(
            {
                "leadership": [
                    {
                        "name": "Alice Example",
                        "role": "CEO",
                        "linkedin_url": None,
                        "evidence": [
                            {
                                "source_url": source_url,
                                "supporting_text": excerpt,
                            }
                        ],
                        "confidence_score": 0.9,
                    }
                ]
            }
        )

        class FakeLLM:
            request_options: dict[str, object]

            def send_prompt(self, _prompt: str, **kwargs: object) -> LLMResponse:
                self.request_options = kwargs
                return LLMResponse(content, "test-model", None, None, None)

        llm = FakeLLM()
        leaders = _verify_external_leadership(llm, discovery)  # type: ignore[arg-type]
        schema = llm.request_options["json_schema"]

        self.assertEqual(len(leaders), 1)
        self.assertIsInstance(schema, dict)
        assert isinstance(schema, dict)
        self.assertEqual(schema["type"], "object")
        self.assertFalse(schema["additionalProperties"])
        self.assertIn("leadership", schema["required"])
        self.assertTrue(llm.request_options["json_mode"])

        def assert_nested_objects_are_strict(node: object) -> None:
            if isinstance(node, dict):
                if node.get("type") == "object":
                    properties = node.get("properties", {})
                    self.assertIsInstance(properties, dict)
                    self.assertFalse(node.get("additionalProperties", True))
                    self.assertEqual(node.get("required"), list(properties))
                for value in node.values():
                    assert_nested_objects_are_strict(value)
            elif isinstance(node, list):
                for value in node:
                    assert_nested_objects_are_strict(value)

        assert_nested_objects_are_strict(schema)

    def test_company_source_id_limit_is_in_strict_schema(self) -> None:
        schema = _strict_json_schema()
        properties = schema["properties"]
        self.assertIsInstance(properties, dict)
        source_ids_schema = properties["source_ids"]
        self.assertIsInstance(source_ids_schema, dict)
        self.assertEqual(source_ids_schema["maxItems"], 4)

    def test_csv_report_writes_one_row_per_leader(self) -> None:
        company = {
            "enrichment": {
                "company_name": "Example, Inc.",
                "website": "https://example.test",
                "company_overview": 'A "quoted", short overview.',
                "industry": None,
                "products_and_services": [
                    "API lifecycle, testing",
                    "Analytics; planning",
                ],
                "target_customers": None,
                "ideal_customer_profile": None,
                "public_emails": [],
                "leadership": [
                    {
                        "name": "Alice Example",
                        "role": "CEO",
                        "linkedin_url": None,
                        "confidence_score": 0.9,
                        "evidence": [
                            {
                                "source_url": "https://example.test/about",
                                "supporting_text": "Alice is CEO.",
                            }
                        ],
                    },
                    {
                        "name": "Bob Example",
                        "role": "CTO",
                        "linkedin_url": "https://linkedin.com/in/bob-example",
                        "confidence_score": 0.8,
                        "evidence": [],
                    },
                ],
                "sources": [
                    {
                        "source_url": "https://example.test/about",
                        "supporting_text": "Example builds software.",
                    }
                ],
                "confidence_score": 0.9,
                "status": "completed",
                "errors": [],
            },
        }
        company_without_leaders = {
            "enrichment": {
                "company_name": "No Leaders, LLC",
                "website": "https://no-leaders.test",
                "leadership": [],
            }
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "output.csv"
            _write_csv_report([company, company_without_leaders], csv_path)

            with csv_path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["Company Name"], "Example, Inc.")
        self.assertEqual(rows[0]["Company Overview"], 'A "quoted", short overview.')
        self.assertEqual(rows[0]["Leader Name"], "Alice Example")
        self.assertEqual(rows[1]["Leader Name"], "Bob Example")
        self.assertEqual(rows[1]["Leader Role"], "CTO")
        self.assertEqual(
            rows[1]["LinkedIn Profile"],
            "https://linkedin.com/in/bob-example",
        )
        self.assertEqual(
            rows[0]["Products and Services"],
            "API lifecycle, testing; Analytics\\; planning",
        )
        self.assertEqual(
            rows[0]["Leadership Evidence URLs"],
            "https://example.test/about",
        )
        self.assertEqual(rows[0]["Leadership Evidence Text"], "Alice is CEO.")
        self.assertEqual(
            rows[0]["Company Evidence URLs"],
            "https://example.test/about",
        )
        self.assertEqual(
            rows[0]["Company Evidence Text"],
            "Example builds software.",
        )
        self.assertEqual(rows[0]["Company Confidence"], "0.9")
        self.assertEqual(rows[0]["Industry"], "")
        self.assertNotIn("External Search", rows[0])
        self.assertEqual(rows[2]["Company Name"], "No Leaders, LLC")
        self.assertEqual(rows[2]["Leader Name"], "")

    def test_max_crawl_pages_configuration_is_validated(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_configured_max_crawl_pages(), 10)
        with patch.dict(os.environ, {"MAX_CRAWL_PAGES": "15"}):
            self.assertEqual(_configured_max_crawl_pages(), 15)
        with patch.dict(os.environ, {"MAX_CRAWL_PAGES": "0"}):
            with self.assertRaises(ValueError):
                _configured_max_crawl_pages()

    def test_tavily_retries_transient_failures_and_counts_attempts(self) -> None:
        class FlakySearchClient:
            attempts = 0

            def search(self, **_kwargs: object) -> dict[str, list[object]]:
                self.attempts += 1
                if self.attempts <= 2:
                    raise ConnectionError("temporary network failure")
                return {"results": []}

        client = FlakySearchClient()
        search = LeadershipSearch(client=client)  # type: ignore[arg-type]
        with patch("app.search.time.sleep") as sleep:
            result = search.discover("Example", "https://example.test")

        self.assertEqual(client.attempts, 5)
        self.assertEqual(result.api_request_attempts, 5)
        self.assertEqual(sleep.call_count, 2)

    def test_groq_retries_transient_failures_and_reports_attempts(self) -> None:
        class FakeCompletions:
            attempts = 0

            def create(self, **_kwargs: object) -> SimpleNamespace:
                self.attempts += 1
                if self.attempts <= 2:
                    raise APIConnectionError(
                        request=httpx.Request(
                            "POST",
                            "https://api.groq.com/openai/v1/chat/completions",
                        )
                    )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content='{"ok": true}')
                        )
                    ],
                    model="test-model",
                    usage=SimpleNamespace(
                        prompt_tokens=8,
                        completion_tokens=3,
                        total_tokens=11,
                    ),
                )

        completions = FakeCompletions()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )
        llm = GroqLLM.__new__(GroqLLM)
        llm.model_name = "test-model"
        llm.client = client
        with patch("app.llm.time.sleep") as sleep:
            response = llm.send_prompt("test")

        self.assertEqual(response.request_attempts, 3)
        self.assertEqual(completions.attempts, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_cost_tracker_counts_retries_without_inventing_usage(self) -> None:
        tracker = CostTracker(
            {"test-model": ModelPricing(1.0, 1.0)}
        )
        response = LLMResponse(
            content="{}",
            model="test-model",
            prompt_tokens=8,
            completion_tokens=3,
            total_tokens=11,
            request_attempts=3,
        )
        tracker.record_request(response, company_name="Example")
        summary = tracker.summary()
        company_summary = summary["per_company"]["Example"]

        self.assertEqual(summary["api_request_count"], 3)
        self.assertEqual(summary["logical_api_call_count"], 1)
        self.assertEqual(company_summary["requests_with_usage"], 1)
        self.assertEqual(company_summary["requests_without_usage"], 2)
        self.assertIsNone(company_summary["estimated_api_cost_usd"])

    def test_cost_tracker_import_has_no_sample_output(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-c", "import app.cost_tracker"],
            cwd=project_dir,
            capture_output=True,
            check=True,
            text=True,
        )

        self.assertEqual(completed.stdout, "")
