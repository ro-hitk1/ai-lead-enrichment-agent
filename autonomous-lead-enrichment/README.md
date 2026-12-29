# Autonomous Lead Enrichment Agent

An AI-powered company research agent that automates website research, discovers relevant company information, identifies publicly available leadership details, and generates structured lead-enrichment reports in JSON and CSV formats.

The system combines browser automation, website crawling, LLM-powered extraction, and external web search to reduce manual company research.

**Target Companies:** Postman · Supabase · Vapi

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete system architecture, module responsibilities, and data flow.

## Key Features

- **Automated Website Research:** Visits company websites using Playwright.
- **Intelligent Page Discovery:** Finds relevant internal pages such as About, Products, Solutions, Leadership, and Contact.
- **Clean Content Extraction:** Processes website content using BeautifulSoup and Trafilatura.
- **AI-Powered Enrichment:** Uses Groq to extract structured company information.
- **Leadership Discovery:** Searches for publicly available leadership information using Tavily.
- **Leadership Verification:** Uses LLM-based verification to assess discovered leadership information.
- **Evidence-Based Results:** Maintains supporting source URLs and relevant excerpts.
- **Confidence Scoring:** Represents the reliability of extracted information.
- **Usage Tracking:** Records Groq token usage and optionally estimates API costs.
- **Resilient Processing:** Handles website failures, timeouts, missing content, and API errors independently.
- **Multiple Export Formats:** Generates detailed JSON reports and CSV lead-enrichment summaries.

## Information Collected

For each company, the agent attempts to identify:

| Category | Information |
|---|---|
| Company Profile | Name, website, overview, industry |
| Business Details | Products, services, target customers |
| Customer Research | Ideal Customer Profile (ICP) |
| Contact Information | Publicly listed business emails |
| Leadership | Names and professional roles |
| Professional Profiles | Public LinkedIn profile URLs |
| Evidence | Source URLs and supporting excerpts |
| Reliability | Confidence scores and verification status |
| Execution | Processing status, errors and API usage |

Unavailable or unverified information is not treated as confirmed information.

## System Architecture

The application follows a modular architecture:

```text
Company URLs
     |
     v
Main Application (main.py)
     |
     v
Browser Automation (browser.py)
     |
     v
Website Crawler (crawler.py)
     |
     v
Clean Website Content
     |
     +-----------------------+
     |                       |
     v                       v
Company Information     External Leadership
Extraction              Discovery
     |                       |
     v                       v
Groq LLM                Tavily Search
     |                       |
     +-----------+-----------+
                 |
                 v
       Leadership Verification
                 |
                 v
       Pydantic Validation
                 |
                 v
       Evidence & Confidence
                 |
                 v
       Cost and Usage Tracking
                 |
                 v
          Output Generation
             /       \
            v         v
       output.json  output.csv
```

## Project Structure

```text
autonomous-lead-enrichment/
│
├── app/
│   ├── __init__.py
│   ├── browser.py
│   ├── crawler.py
│   ├── extractor.py
│   ├── llm.py
│   ├── schemas.py
│   ├── search.py
│   └── cost_tracker.py
│
├── output/
│   ├── output.json
│   └── output.csv
│
├── tests/
│   └── ...
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── ARCHITECTURE.md
└── README.md
```

## Requirements

- Python 3
- Windows PowerShell
- Groq API key
- Tavily API key
- Internet connection
- Playwright Chromium browser

## Local Setup

Run all commands from the `autonomous-lead-enrichment` project directory.

### 1. Create a virtual environment

```powershell
py -3 -m venv .venv
```

### 2. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Install Playwright Chromium

```powershell
python -m playwright install chromium
```

### 5. Configure environment variables

Create your local `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure your API credentials:

```dotenv
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key

MAX_CRAWL_PAGES=10
```

**API configuration:**

- `GROQ_API_KEY`: Used for structured company information extraction and leadership verification.
- `TAVILY_API_KEY`: Used for external leadership discovery and web search.

Keep `.env` private. It is ignored by Git and must never be committed to the repository.

## Configuration Options

The application supports the following optional environment variables:

| Variable | Default | Description |
|---|---|---|
| `MAX_CRAWL_PAGES` | `10` | Maximum pages crawled per company |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model used for extraction |
| `GROQ_INPUT_COST_PER_MILLION_TOKENS` | Not set | Optional input token pricing |
| `GROQ_OUTPUT_COST_PER_MILLION_TOKENS` | Not set | Optional output token pricing |
| `LOG_LEVEL` | `INFO` | Application logging level |

To enable estimated Groq API costs, configure both pricing variables using the applicable provider pricing:

```dotenv
GROQ_INPUT_COST_PER_MILLION_TOKENS=your_input_price
GROQ_OUTPUT_COST_PER_MILLION_TOKENS=your_output_price
```

Prices are not hardcoded into the application. Estimated costs depend on the configured pricing values and recorded token usage.

## Running the Agent

Once the virtual environment is activated and API keys are configured, execute:

```powershell
python main.py
```

The default execution processes:

1. https://postman.com
2. https://supabase.com
3. https://vapi.ai

Each company is processed independently, allowing the application to continue researching other companies when an individual website or API request fails.

## Generated Reports

The application generates two reports inside the `output/` directory.

### 1. JSON Report

**File:** `output/output.json`

Contains the complete enrichment results, including:

- Company information
- Products and services
- Target customers and ICP
- Leadership details
- External search results
- Supporting evidence and source URLs
- Confidence and verification information
- Processing status and errors
- Groq token usage summary

JSON preserves the nested structure and raw external search results.

### 2. CSV Report

**File:** `output/output.csv`

Designed for spreadsheet applications and lead-management workflows.

- One row per verified leader.
- Company details repeated for each leader.
- Companies without leaders still receive a row.
- List values are semicolon-separated.
- Evidence URLs and supporting excerpts are stored in separate columns.
- Unavailable values are represented as blank cells.

## Testing

Run the offline regression tests:

```powershell
python -m unittest discover -s tests -v
```

The regression tests use mocks and do not make live Groq or Tavily API requests.

They are intended to verify application behaviour without consuming API credits.

## Reliability and Data Quality

The application is designed with the following safeguards:

- Individual website failures should not stop the complete research workflow.
- Missing information is represented as unavailable rather than fabricated.
- Extracted claims retain supporting source information where available.
- External search results are distinguished from official company website information.
- Leadership details should be verified before being included as confirmed leaders.
- Confidence scores should reflect the quality of supporting evidence.
- Token usage is based on provider-reported usage where available.
- Estimated API costs are calculated only when pricing configuration is supplied.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Playwright | Browser automation |
| BeautifulSoup | HTML parsing |
| Trafilatura | Website content extraction |
| Groq API | LLM-powered research |
| Pydantic | Data validation |
| Tavily | External web search |
| python-dotenv | Environment management |
| JSON / CSV | Report generation |
| unittest | Regression testing |

## Future Improvements

- Parallel processing of multiple companies.
- Advanced multi-step agentic research.
- Improved source verification and deduplication.
- Additional search providers.
- Interactive lead-enrichment dashboard.
- Lead prioritization and qualification.
- Excel report export.

## Author

**Rohit Kumar**


- GitHub: [ro-hitk1](https://github.com/ro-hitk1)
- LinkedIn: [rohitk678](https://www.linkedin.com/in/rohitk678/)

---

*Developed as an AI engineering project demonstrating browser automation, LLM integration, autonomous web research, structured information extraction, and data enrichment.*