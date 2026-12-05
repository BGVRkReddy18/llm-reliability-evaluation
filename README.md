# LLM Checkpoint — Testing, Regression Detection & Live Monitoring for LLM Apps

LLM Checkpoint catches it when an AI application gets worse. It sends a test set to a real model, grades every answer with deterministic checks, decides with statistics whether a change made things worse or the difference is just noise, blocks the pull request in CI if it did, and keeps grading live production traffic afterwards.

```
 prompts/v2.txt ─┐
                 ├─► model (Ollama / OpenAI-compatible / Claude / mock) ─► 9 checks ─► SQLite
 datasets/*.jsonl┘          × N attempts per case, in parallel                          │
                                                                                         ▼
      dashboard  ◄──  regression report (Fisher exact / z-test)  ──►  CI quality gate (exit 1)
                                                                                         ▲
 your production app ──► POST /monitor/events ──► rolling pass rate ──► alert + webhook ─┘
```

## Why

LLM output changes when you edit a prompt, switch models or a provider updates one, and the same prompt can give different answers on different calls. A test that passed once proves little. LLM Checkpoint deals with both problems:

- **Change detection**: compare any two runs case by case and see what broke and what got fixed.
- **Randomness**: run each case N times, report pass rates with confidence intervals, flag *flaky* cases, and test whether a drop is **statistically significant** or plausibly noise.

> **Honest scope:** the built-in checks verify structure, keywords, patterns, lexical similarity and term overlap with the context. They do **not** prove an answer is factually correct. Pair them with human review or the optional LLM-as-judge for deeper quality signals.

## Features

| Area | What you get |
|---|---|
| **Live evaluation** | Ollama, any OpenAI-compatible API (OpenAI, vLLM, LM Studio, llama.cpp), Claude via the official Anthropic SDK, and a deterministic mock with tunable flakiness for offline demos |
| **Prompt versioning** | `prompts/<version>.txt` templates with `{input}` / `{context}`; each run stores the version and a fingerprint of the template text |
| **9 checks** | non-empty, valid JSON, required keywords, required fields, abstention, schema compliance, **regex**, **similarity** (token F1 vs a reference answer), **groundedness** (share of answer terms found in the context) |
| **Repeats & statistics** | `--repeats N` per case, Wilson 95% confidence intervals, flaky-case detection, per-case Fisher exact test, run-level two-proportion z-test |
| **Cost & latency** | Real token usage from providers (never estimated), cost from your prices, mean and p95 model latency |
| **LLM-as-judge** | Optional 1–5 scoring of relevance, groundedness and instruction-following; can fail cases under a minimum score |
| **CI quality gate** | `llm-checkpoint gate` exits 1 on regressions, a pass-rate floor, a maximum drop or new flaky cases; writes a GitHub job summary |
| **Reports** | Self-contained HTML run and comparison reports, JSON exports, Markdown gate summaries |
| **Dashboard** | Run trend with confidence band, per-case pass rates, failures with the model's actual response, side-by-side comparison, live monitor; light and dark themes; no external assets |
| **Real-time monitoring** | `POST /monitor/events` grades production traffic as it happens; rolling pass rate, latency, failure breakdown, alerts to logs, the dashboard and a webhook |
| **Offline-first** | All 113 tests and the mock workflow run without API keys, internet or a running model |

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional

python -m pytest -q             # 113 passed
```

### 1. Replay stored responses (deterministic)

```bash
python -m app.cli run -d datasets/v1/cases.jsonl --run-id run-v1
python -m app.cli run -d datasets/v2/cases.jsonl --run-id run-v2
python -m app.cli compare -b run-v1 -c run-v2
```

### 2. Live evaluation with repeats

```bash
# Offline demo: a healthy baseline and a candidate that answers vaguely 40% of the time
python -m app.cli run -d datasets/live/cases.jsonl -p mock --prompt prompts/v1.txt -n 10 --run-id live-v1
python -m app.cli run -d datasets/live/cases.jsonl -p mock --prompt prompts/v2.txt -n 10 \
    --flakiness 0.4 --seed 3 --run-id live-v2

# Real models
python -m app.cli run -d datasets/live/cases.jsonl -p ollama -m llama3 --prompt prompts/v1.txt -n 5 -j 4
python -m app.cli run -d datasets/live/cases.jsonl -p openai -m <model> --prompt prompts/v1.txt -n 5 \
    --price-in 0.15 --price-out 0.60
python -m app.cli run -d datasets/live/cases.jsonl -p anthropic --prompt prompts/v1.txt -n 5 \
    --price-in 4 --price-out 20                 # needs: pip install anthropic
```

Output of the demo candidate run:

```
================================================================
Run ID        : live-v2
Prompt Version: v2
Model         : mock
Repeats       : 10 per case
Total         : 80
Passed        : 59
Failed        : 21
Pass Rate     : 73.8%  (95% CI 63.2%–82.1%)
================================================================

Flaky cases (passed on some attempts, failed on others):
  ~ live-001: 6/10 passed
  ~ live-002: 8/10 passed
  ...
```

### 3. Compare and gate

```bash
python -m app.cli compare -b live-v1 -c live-v2 --html reports/compare.html
python -m app.cli gate -b live-v1 -c live-v2 --fail-on significant --max-drop 0.05
echo $?    # 1 → the build fails
```

```
Regression Report
Baseline : live-v1  (100.0%)
Current  : live-v2  (73.8%)
Overall  : -26.2 pts, p=0.000

⚠ Regressions (7):
  ✗ live-001: 100.0% → 60.0% [likely noise, p=0.087] Missing keywords: ['Paris']; ...

❌ GATE FAILED
   - Overall pass rate dropped 26.2% (statistically significant, p=0.000)
   - Pass rate dropped 26.2% (allowed 5.0%)
```

With `--fail-on significant`, a single case slipping from 10/10 to 8/10 is treated as possible noise. A broad, significant drop across the run still fails the gate. Runs with one attempt per case cannot be tested statistically, so their regressions always count.

### 4. Dashboard and API

```bash
python -m app.cli serve          # http://127.0.0.1:8000  (API docs at /docs)
```

From the dashboard you can start replay or live runs, inspect the trend and per-case pass rates, read each failure next to the model's actual response, compare two runs with the gate verdict, and watch the live monitor.

### 5. Real-time monitoring

Send each production interaction to the API, either raw:

```bash
curl -X POST http://127.0.0.1:8000/monitor/events -H "Content-Type: application/json" -d '{
  "app": "support-bot", "input": "Where is my order?", "response": "It ships tomorrow.",
  "latency_ms": 640, "checks": ["non_empty", "abstention"]
}'
```

or with the bundled client, which never raises and can send from a background thread:

```python
from app.client import CheckpointClient

checkpoint = CheckpointClient("http://127.0.0.1:8000", app="support-bot", background=True)
checkpoint.record(question, answer, latency_ms=elapsed, required_keywords=["refund"])
```

`GET /monitor/stats?app=support-bot` returns the rolling pass rate with its confidence interval, latency, a failure breakdown and the alert state. An alert fires when the pass rate over the last `MONITOR_WINDOW` events drops below `MONITOR_ALERT_THRESHOLD`, after at least `MONITOR_MIN_EVENTS` events. Firing and resolving are logged and, if `MONITOR_WEBHOOK_URL` is set, POSTed as Slack-compatible JSON.

Try it without a real app:

```bash
python -m app.cli simulate --events 200 --degrade-after 120 --app support-bot
# Sent 200 events (39 failed). Window pass rate: 65.0%  alert=ON
```

## CI integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs the unit tests on Python 3.11–3.13, then runs a baseline and a candidate prompt and gates the candidate. Reports are uploaded as build artifacts and the verdict appears in the job summary. It uses the mock provider by default. To gate a real model, set `PROVIDER` and add the matching secret (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`).

Gate options:

| Flag | Fails the gate when |
|---|---|
| `--max-regressions N` | more than N cases regressed (default 0) |
| `--fail-on significant` | only significant per-case drops count, plus any significant run-level drop |
| `--min-pass-rate 0.9` | the candidate's pass rate is below 90% |
| `--max-drop 0.05` | the pass rate fell by more than 5 points |
| `--max-new-flaky N` | more than N cases became flaky |

## Checks

| Check | Passes when | Settings |
|---|---|---|
| `non_empty` | the response has non-whitespace text | |
| `valid_json` | the response parses as JSON | |
| `required_keywords` | every keyword appears (case-insensitive) | `required_keywords` |
| `required_fields` | the JSON object has every key | `required_fields` |
| `abstention` | the model refuses when it should, and answers when it should | `expect_abstention` |
| `schema_compliance` | top-level JSON types match the schema | `expected_json_schema` |
| `regex` | every pattern matches | `regex_patterns` |
| `similarity` | token F1 against the reference answer ≥ threshold | `expected_response`, `similarity_threshold` (0.6) |
| `groundedness` | share of the answer's content words found in the context ≥ threshold | `context`, `groundedness_threshold` (0.5) |

## Datasets and prompts

Test cases are JSONL, one per line, validated with Pydantic:

```json
{"id": "live-002", "input": "Who wrote Hamlet?",
 "context": "Hamlet is a tragedy written by William Shakespeare around 1600.",
 "expected_behavior": "Names William Shakespeare.",
 "expected_response": "Hamlet was written by William Shakespeare.",
 "checks": ["non_empty", "required_keywords", "similarity"],
 "required_keywords": ["Shakespeare"]}
```

| Dataset | Purpose |
|---|---|
| `datasets/v1`, `datasets/v2` | Stored responses: replay mode and the regression demo |
| `datasets/live` | Questions only: for live model runs |

Never edit a published version in place. Add `datasets/v3/` or `prompts/v3.txt`, so old runs stay comparable.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_PATH` | `data/llm_checkpoint.db` | SQLite database |
| `LOG_LEVEL` | `INFO` (API), `WARNING` (CLI) | Logging level |
| `LLM_REQUEST_TIMEOUT` | `30` | Model request timeout in seconds |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3` | Ollama |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | `https://api.openai.com/v1` / — / — | OpenAI-compatible endpoint |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | — / `claude-opus-5-5` | Claude (or authenticate with `ant auth login`) |
| `ANTHROPIC_EFFORT` | model default | Optional effort level (`low` … `max`) |
| `ANTHROPIC_FALLBACKS` | `on` | Server-side refusal fallbacks; the model that actually answered is recorded per result. Set `off` to evaluate the chosen model strictly |
| `MONITOR_WINDOW` / `MONITOR_ALERT_THRESHOLD` / `MONITOR_MIN_EVENTS` | `100` / `0.8` / `10` | Alerting |
| `MONITOR_WEBHOOK_URL` | — | Where alerts are POSTed |

## API

| Method & path | Purpose |
|---|---|
| `GET /` | Dashboard |
| `POST /evaluate` | Grade one response |
| `POST /runs` | Run a dataset (replay, or live with `provider`, `prompt`, `repeats`) |
| `GET /runs`, `GET /runs/{id}`, `DELETE /runs/{id}` | Runs |
| `GET /runs/{id}/regressions/{baseline}` | Regression report |
| `GET /runs/{id}/gate/{baseline}` | Gate decision |
| `GET /runs/{id}/report.html`, `GET /runs/{id}/compare/{baseline}.html` | HTML reports |
| `GET /datasets` | Available datasets, prompts and providers |
| `POST /monitor/events`, `GET /monitor/stats`, `GET /monitor/apps` | Live monitoring |

`POST /runs` only accepts dataset and prompt paths inside `datasets/` and `prompts/`.

## Project structure

```
app/
├── main.py               # FastAPI app: runs, gate, reports, monitoring, dashboard
├── cli.py                # run · compare · gate · report · list-runs · serve · simulate
├── runner.py             # live/replay engine: repeats, concurrency, cost, judge
├── evaluator.py          # the 9 deterministic checks
├── stats.py              # Wilson interval, Fisher exact, two-proportion z-test
├── storage.py            # SQLite persistence, migrations, statistical comparison
├── gate.py               # CI quality-gate rules
├── monitor.py            # live grading, rolling window, alerts, webhook
├── client.py             # drop-in client for production apps
├── provider.py           # provider interface, Mock, Ollama, OpenAI-compatible, judge
├── anthropic_provider.py # Claude via the official SDK (optional)
├── prompts.py            # versioned prompt templates
├── reports.py            # HTML and Markdown reports
├── dataset.py            # JSONL loader
├── schemas.py            # Pydantic models
└── static/dashboard.html # dashboard (vanilla JS + SVG, no external assets)
datasets/{v1,v2,live}/    prompts/{v1,v2}.txt    tests/    .github/workflows/ci.yml
```

## Known limitations

- **Checks are not fact-checking.** Keywords, similarity and groundedness are lexical. A wrong claim built from the right words can pass.
- **Similarity is lexical**, so synonyms are not recognised. An embedding-based check would catch paraphrases.
- **Groundedness is a heuristic** based on term overlap, not entailment.
- **Judge scores are estimates** from another model, not ground truth.
- **Statistics need samples.** Use `--repeats 5` or more for meaningful per-case significance. One attempt per case gives a plain PASS/FAIL comparison.
- **SQLite and a single process.** Fine for a team tool or CI. A large production monitoring deployment would want Postgres and a queue.
- **No authentication on the API.** Run it on a private network or behind a reverse proxy with auth.

## License

MIT — see [LICENSE](LICENSE).
