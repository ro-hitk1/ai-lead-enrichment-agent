import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlsplit

from dotenv import load_dotenv
from requests.exceptions import RequestException
from tavily import TavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    TimeoutError as TavilyTimeoutError,
    UsageLimitExceededError,
)


_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_MAX_TRANSIENT_RETRIES = 2
_RETRY_BACKOFF_SECONDS = 0.5
_MAX_RETRY_AFTER_SECONDS = 5.0
_logger = logging.getLogger(__name__)
_LEADERSHIP_TERMS = (
    "leadership",
    "team",
    "board",
    "founder",
    "executive",
    "management",
    "chief",
    "ceo",
    "cto",
    "coo",
    "cfo",
    "president",
    "vice president",
    "director",
    "head of",
)
_ROLE_PATTERNS = (
    ("Co-Founder", re.compile(r"\bco[- ]founder\b", re.IGNORECASE)),
    ("Founder", re.compile(r"\bfounder\b", re.IGNORECASE)),
    ("Chief Executive Officer", re.compile(r"\bchief executive officer\b", re.IGNORECASE)),
    ("CEO", re.compile(r"\bceo\b", re.IGNORECASE)),
    ("Chief Technology Officer", re.compile(r"\bchief technology officer\b", re.IGNORECASE)),
    ("CTO", re.compile(r"\bcto\b", re.IGNORECASE)),
    ("Chief Operating Officer", re.compile(r"\bchief operating officer\b", re.IGNORECASE)),
    ("COO", re.compile(r"\bcoo\b", re.IGNORECASE)),
    ("Chief Financial Officer", re.compile(r"\bchief financial officer\b", re.IGNORECASE)),
    ("CFO", re.compile(r"\bcfo\b", re.IGNORECASE)),
    ("President", re.compile(r"\bpresident\b", re.IGNORECASE)),
    ("Vice President", re.compile(r"\bvice president\b|\bvp\b", re.IGNORECASE)),
    ("Director", re.compile(r"\bdirector\b", re.IGNORECASE)),
    ("Head", re.compile(r"\bhead of\b", re.IGNORECASE)),
)
_PERSON_TOKEN = r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ0-9'’.-]*"
_PERSON_PATTERN = rf"{_PERSON_TOKEN}(?:\s+{_PERSON_TOKEN}){{1,3}}"
_ROLE_PATTERN = (
    r"(?:co[- ]founder|founder|chief executive officer|ceo|"
    r"chief technology officer|cto|chief operating officer|coo|"
    r"chief financial officer|cfo|president|vice president|vp|"
    r"director|(?:field\s+)?cto|head of [a-z][a-z &-]{0,35})"
)
_ROLE_SEQUENCE_PATTERN = (
    rf"{_ROLE_PATTERN}(?:\s*(?:&|and|/)\s*{_ROLE_PATTERN})*"
)


class LeadershipSearchError(RuntimeError):
    """Base exception for leadership search configuration failures."""


class SearchConfigurationError(LeadershipSearchError):
    """Raised when the Tavily API key or search configuration is missing."""


@dataclass(frozen=True)
class SearchEvidence:
    """A search result with its original URL, snippet, and source type."""

    source_url: str
    title: str
    supporting_text: str
    source_type: Literal["company_website", "external_search"]
    result_type: Literal["leadership", "linkedin_profile"]
    score: Optional[float]


@dataclass
class LeadershipCandidate:
    """A person whose role is explicitly associated with the company in a result."""

    name: str
    role: str
    linkedin_url: Optional[str] = None
    evidence: list[SearchEvidence] = field(default_factory=list)


@dataclass
class LeadershipSearchResult:
    """Leadership evidence discovered for one company."""

    company_name: str
    website: str
    candidates: list[LeadershipCandidate] = field(default_factory=list)
    leadership_sources: list[SearchEvidence] = field(default_factory=list)
    linkedin_sources: list[SearchEvidence] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    api_request_attempts: int = 0


class LeadershipSearch:
    """Search Tavily for company leadership sources and public LinkedIn profiles."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_results: int = 5,
        client: Optional[TavilyClient] = None,
    ) -> None:
        if max_results <= 0:
            raise ValueError("max_results must be greater than zero.")

        load_dotenv(dotenv_path=_ENV_FILE)
        if client is None:
            resolved_api_key = api_key or os.getenv("TAVILY_API_KEY")
            if not resolved_api_key:
                raise SearchConfigurationError(
                    f"TAVILY_API_KEY is missing. Add it to {_ENV_FILE} or the environment."
                )
            client = TavilyClient(api_key=resolved_api_key)

        self.client = client
        self.max_results = max_results

    def discover(self, company_name: str, website: str) -> LeadershipSearchResult:
        """Return source-backed leadership and LinkedIn results for a company."""
        company_name = company_name.strip()
        if not company_name:
            raise ValueError("company_name must not be empty.")

        company_domain = _get_company_domain(website)
        result = LeadershipSearchResult(company_name=company_name, website=website)
        queries = [
            (
                "leadership",
                f'site:{company_domain} "{company_name}" leadership team founders executives',
                [company_domain],
            ),
            (
                "leadership",
                f'"{company_name}" "{company_domain}" CEO CTO founder leadership executives',
                None,
            ),
            (
                "linkedin_profile",
                f'site:linkedin.com/in "{company_name}" CEO CTO founder executive',
                ["linkedin.com"],
            ),
        ]
        seen_evidence: set[tuple[str, str]] = set()
        candidate_index: dict[str, LeadershipCandidate] = {}

        for result_type, query, include_domains in queries:
            try:
                response = self._search_with_retries(
                    result,
                    query=query,
                    search_depth="basic",
                    max_results=self.max_results,
                    include_domains=include_domains,
                    include_answer=False,
                )
            except UsageLimitExceededError:
                result.errors.append(
                    f"Tavily usage limit reached during {result_type} search."
                )
                break
            except (InvalidAPIKeyError, MissingAPIKeyError, ForbiddenError):
                result.errors.append(
                    f"Tavily authorization failed during {result_type} search."
                )
                break
            except BadRequestError:
                result.errors.append(f"Tavily rejected the {result_type} search request.")
                continue
            except (TavilyTimeoutError, RequestException):
                result.errors.append(
                    f"Tavily {result_type} search failed after transient retries."
                )
                continue

            raw_results = response.get("results") if isinstance(response, dict) else None
            if not isinstance(raw_results, list):
                result.errors.append(
                    f"Tavily returned malformed results for {result_type} search."
                )
                continue

            for raw_result in raw_results:
                evidence = _to_evidence(raw_result, result_type, company_domain)
                if evidence is None:
                    continue

                combined_text = f"{evidence.title} {evidence.supporting_text}"

                if result_type == "linkedin_profile":
                    if (
                        not _is_linkedin_profile(evidence.source_url)
                        or not _mentions_company(
                            evidence.title, company_name, company_domain
                        )
                        or _find_role(evidence.title) is None
                    ):
                        continue
                    self._add_evidence(
                        result.linkedin_sources, evidence, seen_evidence
                    )
                else:
                    relevant_text = (
                        combined_text
                        if evidence.source_type == "company_website"
                        else evidence.title
                    )
                    if not _mentions_company(
                        relevant_text, company_name, company_domain
                    ) or not _has_leadership_signal(relevant_text):
                        continue
                    self._add_evidence(
                        result.leadership_sources, evidence, seen_evidence
                    )

                linkedin_url = (
                    evidence.source_url
                    if _is_linkedin_profile(evidence.source_url)
                    else None
                )
                for candidate_name, candidate_role, candidate_excerpt in _candidate_details(
                    evidence,
                    company_name,
                    company_domain,
                ):
                    candidate_evidence = SearchEvidence(
                        source_url=evidence.source_url,
                        title=evidence.title,
                        supporting_text=candidate_excerpt,
                        source_type=evidence.source_type,
                        result_type=evidence.result_type,
                        score=evidence.score,
                    )
                    candidate = candidate_index.get(candidate_name.casefold())
                    if candidate is None:
                        candidate = LeadershipCandidate(
                            name=candidate_name,
                            role=candidate_role,
                            linkedin_url=linkedin_url,
                        )
                        candidate_index[candidate_name.casefold()] = candidate
                        result.candidates.append(candidate)
                    else:
                        if _role_priority(candidate_role) > _role_priority(
                            candidate.role
                        ):
                            candidate.role = candidate_role
                        if candidate.linkedin_url is None:
                            candidate.linkedin_url = linkedin_url
                    if candidate_evidence not in candidate.evidence:
                        candidate.evidence.append(candidate_evidence)

        return result

    def _search_with_retries(
        self,
        result: LeadershipSearchResult,
        **search_options: object,
    ) -> dict[str, object]:
        for attempt in range(_MAX_TRANSIENT_RETRIES + 1):
            result.api_request_attempts += 1
            try:
                return self.client.search(**search_options)
            except (TavilyTimeoutError, RequestException) as exc:
                if (
                    attempt >= _MAX_TRANSIENT_RETRIES
                    or not _is_retryable_search_error(exc)
                ):
                    raise

                retry_number = attempt + 1
                delay = _retry_delay_seconds(exc, attempt)
                _logger.warning(
                    "Transient Tavily search failure; retry %d/%d in %.1f seconds.",
                    retry_number,
                    _MAX_TRANSIENT_RETRIES,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError("Tavily retry loop ended unexpectedly.")

    @staticmethod
    def _add_evidence(
        destination: list[SearchEvidence],
        evidence: SearchEvidence,
        seen: set[tuple[str, str]],
    ) -> None:
        key = (evidence.source_url, evidence.result_type)
        if key not in seen:
            seen.add(key)
            destination.append(evidence)


def _is_retryable_search_error(exc: Exception) -> bool:
    if isinstance(exc, TavilyTimeoutError):
        return True
    if isinstance(exc, RequestException):
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        return status_code is None or status_code >= 500
    return False


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    retry_after = headers.get("Retry-After") if isinstance(headers, Mapping) else None
    if retry_after is not None:
        try:
            return min(max(float(retry_after), 0.0), _MAX_RETRY_AFTER_SECONDS)
        except ValueError:
            pass
    return min(
        _RETRY_BACKOFF_SECONDS * (2**attempt),
        _MAX_RETRY_AFTER_SECONDS,
    )


def _get_company_domain(website: str) -> str:
    candidate = website.strip()
    if not candidate:
        raise ValueError("website must not be empty.")
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlsplit(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Expected a valid HTTP or HTTPS website URL, got {website!r}.")
    return parsed.hostname.lower().removeprefix("www.")


def _to_evidence(
    raw_result: object,
    result_type: Literal["leadership", "linkedin_profile"],
    company_domain: str,
) -> Optional[SearchEvidence]:
    if not isinstance(raw_result, dict):
        return None

    source_url = raw_result.get("url")
    if not isinstance(source_url, str) or not _is_http_url(source_url):
        return None

    title = raw_result.get("title")
    content = raw_result.get("content")
    title = title.strip() if isinstance(title, str) else ""
    supporting_text = content.strip() if isinstance(content, str) else ""
    if not title and not supporting_text:
        return None

    score = raw_result.get("score")
    if not isinstance(score, (int, float)) or not isfinite(score):
        score = None
    else:
        score = float(score)

    return SearchEvidence(
        source_url=source_url,
        title=title,
        supporting_text=supporting_text or title,
        source_type=(
            "company_website"
            if _is_company_domain(source_url, company_domain)
            else "external_search"
        ),
        result_type=result_type,
        score=score,
    )


def _is_http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


def _is_company_domain(url: str, company_domain: str) -> bool:
    hostname = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    return hostname == company_domain or hostname.endswith(f".{company_domain}")


def _is_linkedin_profile(url: str) -> bool:
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    return (
        (hostname == "linkedin.com" or hostname.endswith(".linkedin.com"))
        and parsed.path.lower().startswith("/in/")
    )


def _mentions_company(text: str, company_name: str, company_domain: str) -> bool:
    normalized_text = _normalize_phrase(text)
    normalized_name = _normalize_phrase(company_name)
    domain_brand = company_domain.split(".", maxsplit=1)[0]
    normalized_brand = _normalize_phrase(domain_brand)
    padded_text = f" {normalized_text} "
    return (
        bool(normalized_name and f" {normalized_name} " in padded_text)
        or bool(normalized_brand and f" {normalized_brand} " in padded_text)
    )


def _normalize_phrase(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _has_leadership_signal(text: str) -> bool:
    lowered_text = text.casefold()
    return any(term in lowered_text for term in _LEADERSHIP_TERMS) or (
        _find_role(text) is not None
    )


def _find_role(text: str) -> Optional[str]:
    for role, pattern in _ROLE_PATTERNS:
        if pattern.search(text):
            return role
    return None


def _candidate_details(
    evidence: SearchEvidence,
    company_name: str,
    company_domain: str,
) -> list[tuple[str, str, str]]:
    source_url = urlsplit(evidence.source_url)
    path = source_url.path.casefold()
    if any(segment in path for segment in ("/customers/", "/case-studies/")):
        return []

    text = f"{evidence.title}\n{evidence.supporting_text}"
    segments = [
        segment.strip(" -*\t")
        for line in text.splitlines()
        for segment in re.split(r"(?<=[.!?])\s+", line)
        if segment.strip(" -*\t")
    ]
    trusted_page_context = _has_leadership_page_context(
        evidence,
        company_name,
        company_domain,
    )
    company_pattern = _company_alias_pattern(company_name, company_domain)
    candidates: dict[tuple[str, str], tuple[str, str, str]] = {}

    for source_segment in segments:
        segment = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", source_segment)
        company_is_explicit = _mentions_company(
            segment,
            company_name,
            company_domain,
        )
        if not company_is_explicit and not trusted_page_context:
            continue

        patterns = [
            re.compile(
                rf"(?P<name>{_PERSON_PATTERN})\s*,?\s*"
                rf"(?P<role>{_ROLE_SEQUENCE_PATTERN})\s*"
                rf"(?:@|at|of)\s*(?:{company_pattern})\b",
                re.IGNORECASE,
            ),
            re.compile(
                rf"(?P<name>{_PERSON_PATTERN})\s*,\s*"
                rf"(?:{company_pattern})['’]s\s+"
                rf"(?P<role>{_ROLE_SEQUENCE_PATTERN})",
                re.IGNORECASE,
            ),
            re.compile(
                rf"(?P<name>{_PERSON_PATTERN})\s*,?\s*"
                rf"(?:{company_pattern})\s+"
                rf"(?P<role>{_ROLE_SEQUENCE_PATTERN})",
                re.IGNORECASE,
            ),
        ]
        if trusted_page_context:
            patterns.append(
                re.compile(
                    rf"(?P<name>{_PERSON_PATTERN})\s*"
                    rf"\(\s*(?P<role>{_ROLE_SEQUENCE_PATTERN})\s*\)",
                    re.IGNORECASE,
                )
            )
            patterns.append(
                re.compile(
                    rf"(?P<name>{_PERSON_PATTERN})\s*,?\s*"
                    rf"(?P<role>{_ROLE_SEQUENCE_PATTERN})(?=$|[\s,.;)])",
                    re.IGNORECASE,
                )
            )

        for pattern in patterns:
            for match in pattern.finditer(segment):
                name = _clean_person_name(match.group("name"), company_name)
                role = " ".join(match.group("role").strip(" ,.;").split())
                if name is None or _find_role(role) is None:
                    continue
                candidates.setdefault(
                    (name.casefold(), role.casefold()),
                    (name, role, source_segment),
                )

        if trusted_page_context:
            founder_list = re.search(
                r"\b(?:our\s+)?founders?\s*:?\s+([^.!?\n]+)",
                segment,
                re.IGNORECASE,
            )
            if founder_list:
                names_text = re.split(
                    r"\b(?:photograph|pictured)\b",
                    founder_list.group(1),
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
                for possible_name in re.split(
                    r",|\band\b",
                    names_text,
                    flags=re.IGNORECASE,
                ):
                    name = _clean_person_name(possible_name, company_name)
                    if name is not None:
                        candidates.setdefault(
                            (name.casefold(), "founder"),
                            (name, "Founder", source_segment),
                        )

    return list(candidates.values())


def _has_leadership_page_context(
    evidence: SearchEvidence,
    company_name: str,
    company_domain: str,
) -> bool:
    title_and_path = f"{evidence.title} {urlsplit(evidence.source_url).path}"
    if not _mentions_company(title_and_path, company_name, company_domain):
        return False

    if evidence.source_type == "company_website":
        return any(
            term in title_and_path.casefold()
            for term in ("about", "company", "team", "leadership", "founder", "press")
        )

    title = evidence.title.casefold()
    return (
        any(
            term in title
            for term in (
                "leadership",
                "founders",
                "executives",
                "org chart",
                "who leads",
                "company facts",
            )
        )
        and not any(term in title for term in (" vs ", "compare", "comparison"))
        and not any(term in title for term in ("email & phone", "contact information"))
    )


def _company_alias_pattern(company_name: str, company_domain: str) -> str:
    aliases = {
        company_name.strip(),
        company_domain.split(".", maxsplit=1)[0],
    }
    return "(?:" + "|".join(re.escape(alias) for alias in aliases if alias) + ")"


def _clean_person_name(name: str, company_name: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", name).strip(" ,|:-")
    words = re.findall(r"[^\W\d_]+(?:['’.-][^\W\d_]+)*", cleaned)
    role_words = {
        "co",
        "founder",
        "ceo",
        "cto",
        "coo",
        "cfo",
        "chief",
        "officer",
        "president",
        "vice",
        "director",
        "head",
        "field",
    }
    if (
        not 2 <= len(words) <= 4
        or _find_role(cleaned) is not None
        or any(word.casefold().strip(".-") in role_words for word in words)
        or _normalize_phrase(company_name) in _normalize_phrase(cleaned)
        or not all(word[0].isupper() or word.isupper() for word in words)
    ):
        return None
    return " ".join(words)


def _role_priority(role: str) -> int:
    return sum(
        1
        for pattern in _ROLE_PATTERNS
        if pattern[1].search(role)
    )