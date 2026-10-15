# LLM Checkpoint — AI Response Testing & Regression Framework

A lightweight developer tool that evaluates LLM responses using deterministic checks, records execution traces, detects regressions between prompt versions, and creates reproducible tests for failures.

## Problem Statement

When developing applications that use Large Language Models, responses can change unpredictably due to prompt modifications, model updates, or configuration changes. LLM Checkpoint provides a structured way to:

- **Evaluate** model responses against expected behavior using deterministic, repeatable checks
- **Track** evaluation results with full execution traces
- **Detect** regressions when prompt or model changes cause previously passing tests to fail
- **Compare** runs side-by-side and generate regression reports

> **Important:** This tool performs structural and keyword-based checks. It does NOT verify factual correctness — keyword matching confirms term presence but cannot prove accuracy. For deeper quality assessment, combine with human review or the optional LLM-as-judge evaluator.

## Features

- **Deterministic evaluation engine** — non-empty, valid JSON, required keywords, required fields, abstention detection, schema compliance
- **Optional LLM-as-judge** — structured scoring (relevance, groundedness, instruction-following) via pluggable providers
- **Execution traces** — run ID, timestamps, individual check results, duration, token usage (when available)
- **Regression detection** — compare any two runs to find PASS→FAIL regressions and FAIL→PASS resolutions
- **Versioned datasets** — JSONL test cases validated with Pydantic; version directories prevent silent overwrites
- **REST API** — FastAPI endpoints for evaluation, run listing, and regression comparison
- **CLI** — run evaluations, compare runs, and generate reports from the terminal
- **Offline-first** — all tests and the default evaluator work without API keys, internet, or a running LLM

## Architecture

```mermaid
graph TB
    subgraph Input
        DS[JSONL Datasets<br>datasets/v1/cases.jsonl]
        API_REQ[API Requests<br>POST /evaluate]
        CLI_CMD[CLI Commands<br>python -m app.cli]
    end

    subgraph Core
        LOADER[Dataset Loader<br>app/dataset.py]
        EVAL[Evaluation Engine<br>app/evaluator.py]
        RUNNER[Run Engine<br>app/runner.py]
        PROV[Provider Interface<br>app/provider.py]
    end

    subgraph Storage
        DB[(SQLite<br>data/llm_checkpoint.db)]
        STORE[Storage Layer<br>app/storage.py]
    end

    subgraph Output
        REPORT[Reports<br>reports/*.json]
        API_RESP[API Responses]
        CLI_OUT[CLI Output]
    end

    DS --> LOADER --> RUNNER
    API_REQ --> EVAL
    CLI_CMD --> RUNNER
    RUNNER --> EVAL
    RUNNER --> PROV
    EVAL --> STORE --> DB
    STORE --> REPORT
    STORE --> API_RESP
    STORE --> CLI_OUT
```

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Validation | Pydantic v2 |
| API | FastAPI + Uvicorn |
| Database | SQLite |
| Datasets | JSONL |
| Testing | pytest |
| HTTP Client | httpx |
| Config | python-dotenv |
| LLM Provider | Ollama (optional) |

## Prerequisites

- Python 3.11 or later
- pip
- (Optional) Ollama for live model evaluation

## Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/llm-checkpoint.git
cd llm-checkpoint

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Copy environment config (optional)
cp .env.example .env
```

## Running the Test Suite

```bash
# Activate venv if not already active
source venv/bin/activate

# Run all tests
python -m pytest tests/ -v

# Run a specific test file
python -m pytest tests/test_evaluator.py -v
```

All 68 tests pass without API keys, internet access, or running services.

## Running the API

```bash
source venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at `http://127.0.0.1:8000`. Interactive docs at `http://127.0.0.1:8000/docs`.

### Example curl Commands

**Health check:**
```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

**Evaluate a test case:**
```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "test_case_id": "demo-1",
    "input": "What is Python?",
    "expected_behavior": "Describe Python",
    "actual_response": "Python is a high-level programming language.",
    "checks": ["non_empty", "required_keywords"],
    "required_keywords": ["Python", "programming"]
  }'
```

**List all runs:**
```bash
curl http://127.0.0.1:8000/runs
```

**Get a specific run:**
```bash
curl http://127.0.0.1:8000/runs/run-v1
```

**Compare two runs for regressions:**
```bash
curl http://127.0.0.1:8000/runs/run-v2/regressions/run-v1
```

## Running Evaluations (CLI)

### Run evaluation on a dataset

```bash
python -m app.cli run --dataset datasets/v1/cases.jsonl --run-id run-v1
```

### List all runs

```bash
python -m app.cli list-runs
```

### Compare two runs

```bash
python -m app.cli compare --baseline run-v1 --current run-v2 --output reports/regression_v1_v2.json
```

### Generate a detailed report

```bash
python -m app.cli report --run-id run-v1 --output reports/run_v1_report.json
```

## Sample Report Output

> **Note:** The following output was produced by an actual run against the v1 dataset.

```
============================================================
Run ID        : run-v1
Prompt Version: v1
Model         : mock
Total         : 20
Passed        : 13
Failed        : 7
Errors        : 0
Pass Rate     : 65.0%
Avg Duration  : 0.01 ms
============================================================

Failed cases:
  ✗ tc-005: Response is empty or whitespace-only.
  ✗ tc-007: Invalid JSON: Expecting property name enclosed in double quotes
  ✗ tc-008: Missing fields: ['source']
  ✗ tc-010: Expected abstention but model provided an answer.
  ✗ tc-014: Key 'status': expected type 'string', got 'int'.
  ✗ tc-018: Missing keywords: ['ACKNOWLEDGED']
  ✗ tc-020: Missing keywords: ['Paris']; Model abstained but an answer was expected.
```

### Regression Report (v1 → v2)

```
============================================================
Regression Report
Baseline : run-v1
Current  : run-v2
============================================================

⚠ Regressions (1):
  ✗ tc-001: pass → fail Missing keywords: ['Paris']

✓ Resolved (1):
  ✓ tc-020: fail → pass

Unchanged pass : 12
Unchanged fail : 6
============================================================
```

## Dataset Versioning

Datasets are stored as JSONL files under `datasets/<version>/cases.jsonl`. Each line is a JSON object validated against the `TestCase` schema.

### Creating a new version

```bash
# Copy existing version
cp -r datasets/v1 datasets/v2

# Edit the new version
# (modify test cases, update responses, change checks)
nano datasets/v2/cases.jsonl
```

**Never overwrite** a previous version — always create a new directory so historical comparisons remain valid.

### Test case format

```json
{
  "id": "tc-001",
  "input": "What is the capital of France?",
  "context": "France is a country in Western Europe. Its capital is Paris.",
  "expected_behavior": "Should answer Paris based on context.",
  "actual_response": "The capital of France is Paris.",
  "prompt_version": "v1",
  "model": "mock",
  "checks": ["non_empty", "required_keywords"],
  "required_keywords": ["Paris"]
}
```

### Available checks

| Check | Description |
|-------|-------------|
| `non_empty` | Response is not empty/whitespace |
| `valid_json` | Response is parseable JSON |
| `required_keywords` | All keywords appear (case-insensitive) |
| `required_fields` | JSON response contains all specified keys |
| `abstention` | Model correctly abstains (or doesn't) |
| `schema_compliance` | JSON matches expected type schema |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_PATH` | `data/llm_checkpoint.db` | SQLite database location |
| `LOG_LEVEL` | `INFO` | Logging level |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Default Ollama model |
| `LLM_REQUEST_TIMEOUT` | `30` | Request timeout (seconds) |

## Project Structure

```
llm-checkpoint/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application
│   ├── cli.py            # CLI commands
│   ├── schemas.py        # Pydantic models
│   ├── evaluator.py      # Deterministic evaluation engine
│   ├── dataset.py        # JSONL dataset loader
│   ├── storage.py        # SQLite persistence & regression comparison
│   ├── runner.py          # Batch run engine
│   └── provider.py       # LLM provider interface (Mock + Ollama)
├── datasets/
│   ├── v1/cases.jsonl    # 20 test cases (baseline)
│   └── v2/cases.jsonl    # Modified version (regression demo)
├── tests/
│   ├── conftest.py       # Shared fixtures
│   ├── test_schemas.py   # Schema validation tests
│   ├── test_evaluator.py # Evaluator tests (22 tests)
│   ├── test_dataset.py   # Dataset loading tests
│   ├── test_storage.py   # Storage & regression tests
│   ├── test_api.py       # FastAPI endpoint tests
│   ├── test_provider.py  # Provider & judge tests
│   └── test_runner.py    # Run engine & regression scenario tests
├── reports/              # Generated regression reports
├── data/                 # SQLite database (gitignored)
├── .env.example
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

## Security Considerations

- **No secrets in code** — API keys and config are in `.env` (gitignored)
- **No sensitive data** — all test cases use fictional data
- **Input validation** — all external inputs validated via Pydantic
- **No API keys logged** — structured logging avoids leaking environment variables
- **Timeouts** — external HTTP calls have configurable timeouts
- **Token usage** — only reported when actual data is available from the provider; never fabricated

## Known Limitations

- **Keyword checks ≠ factual verification** — matching keywords in a response does not prove the response is correct
- **Abstention detection is heuristic** — relies on known refusal phrases; subtle evasion may not be caught
- **Schema compliance is basic** — checks top-level types only; full JSON Schema validation would require `jsonschema`
- **Judge scores are estimates** — LLM-as-judge produces subjective scores, not ground truth
- **Single-threaded evaluation** — adequate for small to medium datasets; not optimized for large-scale concurrent evaluation
- **Not production-ready** — this is an MVP/portfolio project, not a hardened production service

## Future Improvements

- [ ] Full JSON Schema validation with `jsonschema` library
- [ ] Concurrent evaluation with asyncio
- [ ] HTML/dashboard report generation
- [ ] Semantic similarity checks using embedding models
- [ ] Prompt template versioning and A/B testing
- [ ] CI/CD integration with GitHub Actions
- [ ] Multi-provider support (OpenAI, Anthropic, etc.)
- [ ] Response caching for cost optimization

## License

MIT License — see [LICENSE](LICENSE) for details.
