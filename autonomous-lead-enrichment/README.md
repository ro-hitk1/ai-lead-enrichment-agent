# Autonomous Lead Enrichment Agent

Researches company websites and writes enrichment reports to JSON and CSV.
Run all commands below from the `autonomous-lead-enrichment` project folder.
See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full module map and data flow.

## Requirements

- Python 3
- Windows PowerShell
- Groq and Tavily API keys

## Set up locally

Create and activate a virtual environment, install dependencies, and install
the Playwright browser:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium
```

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set the required API keys:

```dotenv
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
MAX_CRAWL_PAGES=10
```

`GROQ_API_KEY` is used for structured extraction and leadership verification.
`TAVILY_API_KEY` is used for leadership search. `.env` is ignored by Git; do
not commit or share it.

### Optional settings

- `MAX_CRAWL_PAGES`: positive page limit per company; defaults to `10`.
- `GROQ_MODEL`: Groq model name; defaults to `openai/gpt-oss-20b`.
- `GROQ_INPUT_COST_PER_MILLION_TOKENS` and
  `GROQ_OUTPUT_COST_PER_MILLION_TOKENS`: set both to enable estimated Groq
  costs. Prices are not supplied by the application.
- `LOG_LEVEL`: logging level; defaults to `INFO`.

## Run

With the virtual environment active:

```powershell
python main.py
```

The default targets are Postman, Supabase, and Vapi. The run writes:

- `output/output.json` — full enrichment, evidence, external search results,
  processing status, and Groq usage summary.
- `output/output.csv` — one row per verified leader, with company details
  repeated for each leader. Companies with no leaders still receive a row.

In the CSV, list values are semicolon-separated; evidence URLs and excerpts are
in separate columns. Unavailable values are blank. The JSON report retains the
nested data and raw external search results.

## Tests

Run the offline regression tests:

```powershell
python -m unittest discover -s tests -v
```

These tests use mocks and do not call Groq or Tavily.
