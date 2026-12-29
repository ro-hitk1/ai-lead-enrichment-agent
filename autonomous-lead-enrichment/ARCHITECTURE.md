# Project Architecture

## System overview

The project is a Python command-line pipeline. `main.py` processes the
configured company URLs one at a time, combining website content with external
leadership search results. Each company is handled independently; a failure for
one target is recorded and does not stop processing the next target.

There is no database, web server, or user interface. Reports are written to
`output/output.json` and `output/output.csv`.

## End-to-end data flow

```mermaid
flowchart TD
    Start["python main.py"] --> Orchestrator["main.run_workflow"]
    Orchestrator --> Company["main._process_company (per URL)"]

    Company --> Crawler["WebsiteCrawler"]
    Crawler --> Browser["BrowserAutomation (Playwright)"]
    Browser <--> Websites["Company websites"]
    Crawler --> Pages["CrawlResult: pages and crawl errors"]

    Pages --> Extractor["Company fact extractor"]
    Extractor --> Groq["GroqLLM / Groq API"]
    Groq --> Facts["Pydantic-validated company facts"]

    Company --> Search["LeadershipSearch"]
    Search <--> Tavily["Tavily Search API"]
    Search --> Candidates["Candidates and source evidence"]
    Candidates --> Verify["Groq leadership verification"]
    Verify --> Check["Validate citations against search results"]
    Facts --> Merge["Merge company facts and verified leaders"]
    Check --> Merge

    Company -. "Groq tokens and attempt counts" .-> Usage["CostTracker"]
    Merge --> CompanyRecord["Company data, status, and errors"]
    CompanyRecord --> RunReport["Run report"]
    Usage --> RunReport
    RunReport --> JSON["output/output.json"]
    CompanyRecord --> CSV["output/output.csv"]
```

For each target, the workflow:

1. Loads configuration from `.env` and validates the crawl-page limit.
2. Crawls the company website and extracts clean page text.
3. Sends a bounded selection of page text to Groq for structured company facts.
4. Searches Tavily for leadership and public LinkedIn evidence.
5. Asks Groq to verify leadership candidates, then checks each returned
   citation against the evidence Tavily supplied.
6. Combines validated results, records errors and usage, and writes reports.

The diagram shows the data dependencies; `_process_company` executes these
stages sequentially. If company extraction fails, leadership search still runs
using the website host as a fallback company name.

## Components

| Component | Responsibility |
| --- | --- |
| `main.py` | Loads configuration, iterates the default URLs in `TARGET_COMPANIES`, coordinates crawl/extraction/search/verification, determines company status, tracks Groq calls, and writes JSON and CSV. |
| `app/browser.py` | Starts headless Chromium with Playwright, loads rendered pages, waits briefly for body text and network idle, fetches text resources such as robots/sitemap files, and raises typed navigation errors. |
| `app/crawler.py` | Reads robots rules and bounded sitemap data, prioritizes relevant internal links, applies the page cap, detects common bot challenges, and returns cleaned `CrawledPage` objects plus page errors. |
| `app/extractor.py` | Ranks pages, limits LLM input, asks Groq for company facts, validates source IDs, maps them to source URLs and excerpts, and finds public email addresses in collected page text. |
| `app/llm.py` | Wraps Groq requests, supports JSON/strict JSON Schema responses, provides Pydantic response validation, tracks provider-reported tokens, and retries selected transient failures. |
| `app/search.py` | Queries Tavily for company leadership and LinkedIn results, filters and groups evidence into candidates, records errors and request attempts, and retries selected transient failures. |
| `app/schemas.py` | Defines the Pydantic `Evidence`, `Leadership`, and `CompanyEnrichment` models, including confidence-score bounds. |
| `app/cost_tracker.py` | Tracks Groq logical calls, physical request attempts, provider-reported token counts, and cost estimates when model pricing is configured. |
| `tests/test_resilience.py` | Offline regression tests for crawler/browser behavior, provider retries, schemas, configuration, and CSV serialization. Uses mocks instead of live provider calls. |

## Project layout

```text
autonomous-lead-enrichment/
├── app/
│   ├── __init__.py
│   ├── browser.py
│   ├── cost_tracker.py
│   ├── crawler.py
│   ├── extractor.py
│   ├── llm.py
│   ├── schemas.py
│   └── search.py
├── output/
│   ├── output.csv
│   └── output.json
├── tests/
│   └── test_resilience.py
├── .env.example
├── .gitignore
├── ARCHITECTURE.md
├── main.py
├── README.md
└── requirements.txt
```

`.env` is created locally from `.env.example` and is intentionally not listed
because it contains credentials.

## Crawl and extraction boundaries

- The page-attempt limit is controlled by `MAX_CRAWL_PAGES` and defaults to 10.
- Robots and sitemap discovery are separate from that page-attempt limit.
  Sitemap collection is bounded to five sitemap documents and 2,000 URLs.
- Crawling stays on the company domain, respects parsed robots exclusions,
  skips authentication/dashboard routes and common non-HTML assets, and does
  not attempt to bypass bot challenges.
- URL paths, link labels, and `rel=next` links influence crawl priority.
  Prioritization is heuristic; a bounded crawl can still miss useful pages.
- Company extraction sends at most four selected pages and 3,500 source-text
  characters to the LLM. Raw HTML is not sent as extraction content.
- The extractor's source IDs must refer to supplied pages. Company evidence is
  mapped back to those pages; leadership citations are checked against Tavily
  result URLs and excerpts.

## Data contracts

- `CrawledPage`: page URL, title, and cleaned text.
- `CrawlResult`: collected pages and crawl errors.
- `CompanyEnrichment`: company facts, public emails, leadership, evidence,
  confidence, status, and errors.
- `LeadershipSearchResult`: Tavily candidates, leadership/LinkedIn sources,
  errors, and Tavily request-attempt count.
- The JSON report groups each company's `enrichment` with its raw
  `external_search` result. A top-level `usage_summary` contains Groq token,
  attempt, and cost-accounting totals.

## Failure handling and status

Browser navigation, HTTP status, and timeout failures use explicit error types.
Page failures are collected in the crawl result. Extraction and search failures
are recorded per company; a company-level exception is also caught so later
targets continue.

The final company status is:

- `completed` when processing finishes without recorded errors.
- `partial` when errors occurred but some enrichment data was produced.
- `failed` when errors occurred and no enrichment data was produced.

Groq retries rate-limit, connection, and selected server/timeout failures with
a bounded backoff. Tavily retries selected network, timeout, and server
failures; configuration, authorization, quota, and invalid-request errors are
reported rather than retried.

## Configuration and external services

- Required: `GROQ_API_KEY` and `TAVILY_API_KEY`.
- Optional: `GROQ_MODEL`, `MAX_CRAWL_PAGES`, `LOG_LEVEL`, and both
  `GROQ_INPUT_COST_PER_MILLION_TOKENS` / `GROQ_OUTPUT_COST_PER_MILLION_TOKENS`.
- `.env.example` contains placeholders. The local `.env` file is ignored by
  Git and must not be committed.
- Groq token usage and configured cost estimates are included in the JSON
  summary. Tavily request attempts are recorded per company; Tavily token
  usage and cost are not tracked.
- Python package versions are pinned in `requirements.txt`; Playwright's
  Chromium browser is installed separately.

## Output files

- `output/output.json` is the full report, including nested evidence, external
  search results, processing status, errors, and Groq usage summary.
- `output/output.csv` is a spreadsheet-oriented export with one row per
  verified leader and repeated company details. A company with no leaders still
  gets one row. Evidence URLs and excerpts have separate columns; simple list
  values are semicolon-separated. Raw external search results remain in JSON.

Local setup, environment variables, execution, and test commands are documented
in [README.md](./README.md).
