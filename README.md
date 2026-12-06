# LLM Checkpoint — Testing, Regression Detection & Live Monitoring for LLM Apps

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face-blue)](https://huggingface.co/spaces/krishnareddy07/llm-checkpoint)
[![CI](https://github.com/BGVRkReddy18/llm-reliability-evaluation/actions/workflows/ci.yml/badge.svg)](https://github.com/BGVRkReddy18/llm-reliability-evaluation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**▶ [Try the live demo](https://huggingface.co/spaces/krishnareddy07/llm-checkpoint)**: the dashboard with real llama3.2 vs phi3:mini results (read-only).

LLM Checkpoint catches it when an AI application gets worse. It sends a test set to a real model, grades every answer with deterministic checks, decides with statistics whether a change made things worse or the difference is just noise, blocks the pull request in CI if it did, and keeps grading live production traffic afterwards. It can also benchmark several models against each other on the same questions.

```
 prompts/v2.txt ─┐
                 ├─► model (Ollama / OpenAI-compatible / Claude / mock) ─► 10 checks ─► SQLite
 datasets/*.jsonl┘          × N attempts per case, in parallel                          │
                                                                                         ▼
      dashboard  ◄──  regression report (Fisher exact / z-test)  ──►  CI quality gate (exit 1)
                                                                                         ▲
 your production app ──► POST /monitor/events ──► rolling pass rate ──► alert + webhook ─┘
```

![Models view: llama3.2 against phi3:mini on 41 questions, with a leaderboard, pass rate by category and significance tests](docs/images/dashboard-models.png)

*`llama3.2` against `phi3:mini` on 41 questions × 5 attempts, run locally through Ollama. llama3.2 wins 95.6% to 79.0% (p < 0.0001), but almost all of the gap is one skill: phi3 wraps JSON in Markdown code fences. See [the benchmark](#benchmark-llama32-vs-phi3mini).*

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
| **10 checks** | non-empty, valid JSON, required keywords, required fields, abstention, schema compliance, **regex**, **similarity** (token F1 vs a reference answer), **groundedness** (share of answer terms found in the context), **length** (word limits). JSON checks can optionally accept Markdown code fences |
| **Model benchmarking** | `llm-checkpoint benchmark` runs several models on one dataset and ranks them with confidence intervals, per-category scores, latency and tokens, and pairwise significance tests that name the questions where one model is reliably better |
| **Categories** | Tag each case with the skill it tests (grounded QA, abstention, structured output, …) to get pass rates per category |
| **Repeats & statistics** | `--repeats N` per case, Wilson 95% confidence intervals, flaky-case detection, per-case Fisher exact test, run-level two-proportion z-test |
| **Cost & latency** | Real token usage from providers (never estimated), cost from your prices, mean and p95 model latency |
| **LLM-as-judge** | Optional 1–5 scoring of relevance, groundedness and instruction-following; can fail cases under a minimum score |
| **CI quality gate** | `llm-checkpoint gate` exits 1 on regressions, a pass-rate floor, a maximum drop or new flaky cases; writes a GitHub job summary |
| **Reports** | Self-contained HTML run and comparison reports, JSON exports, Markdown gate summaries |
| **Dashboard** | Run trend with confidence band, per-case pass rates, failures with the model's actual response, side-by-side comparison, model leaderboard with per-category bars, live monitor; light and dark themes; no external assets |
| **Real-time monitoring** | `POST /monitor/events` grades production traffic as it happens; rolling pass rate, latency, failure breakdown, alerts to logs, the dashboard and a webhook |
| **Deployable demo** | A read-only dashboard preloaded with real results, as a free static site (one-command Hugging Face deploy) or a Docker server with `DEMO_MODE=true` |
| **Offline-first** | All 158 tests and the mock workflow run without API keys, internet or a running model |

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional

python -m pytest -q             # 158 passed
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

### 4. Benchmark several models

```bash
ollama pull llama3.2
python -m app.cli benchmark -d datasets/bench/cases.jsonl \
    -m ollama:llama3.2 ollama:phi3:mini --prompt prompts/v3.txt -n 5 -j 2 \
    --html reports/benchmark.html --markdown reports/benchmark.md
```

Models are named `provider:model`, so any mix works, for example `ollama:llama3.2 openai:<model> anthropic:claude-opus-5-5`. The command prints a leaderboard, a per-category table and pairwise significance tests, and saves one run per model, so each can be inspected or gated like any other run.

### 5. Dashboard and API

```bash
python -m app.cli serve          # http://127.0.0.1:8000  (API docs at /docs)
```

From the dashboard you can start replay or live runs, inspect the trend and per-case pass rates, read each failure next to the model's actual response, compare two runs with the gate verdict, rank models, and watch the live monitor.

![Runs view: phi3:mini, with pass rate and confidence interval, latency, tokens, per-case pass rates, and each failure next to the model's actual response](docs/images/dashboard-runs.png)

*The Runs view for a `phi3:mini` run. The shorter prompt (v2) made the model wrap its JSON in code fences, so `live-005` fails on every attempt.*

![Compare view: phi3-v1 against phi3-v2, with pass rates, regressions, resolved cases and a significance test for each](docs/images/dashboard-compare.png)

*Comparing the two phi3 runs. The dashboard gates with `--fail-on significant`. With only 3 attempts per question, even a 3/3 → 0/3 drop gives p = 0.10, so the gate passes. The default `--fail-on any` mode fails this change. Use more repeats for statistical gating.*

### 6. Real-time monitoring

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

![Live monitor: rolling pass rate falling below the dashed alert threshold, with the alert banner, latency, failure reasons and recent failures](docs/images/dashboard-live.png)

*The live monitor after the `simulate` command above. This is **simulated** traffic: quality is healthy for 120 events, then degrades, the rolling pass rate crosses the 80% threshold, and the alert fires.*

## Benchmark: llama3.2 vs phi3:mini

Both models ran locally through Ollama on a MacBook, on the 41 questions in [`datasets/bench`](datasets/bench/cases.jsonl), with 5 attempts per question (205 answers per model) and prompt [v3](prompts/v3.txt). The questions cover six skills:

| Category | Questions | What it tests |
|---|---|---|
| grounded_qa | 10 | Answer using only the given context |
| abstention | 6 | Say "I can't tell" when the context lacks the answer |
| structured_output | 6 | Return valid JSON with the requested keys and types |
| instruction_following | 8 | Exact formats: one word, a numbered list, a word limit, "OK and nothing else" |
| reasoning | 6 | Arithmetic, time and percentage word problems |
| extraction | 5 | Pull an email, date, number or code out of text |

### Results

| # | Model | Pass rate | 95% CI | Flaky questions | Avg latency | p95 latency | Tokens |
|---|---|---|---|---|---|---|---|
| 1 | `llama3.2` (3B) | **95.6%** (196/205) | 91.9–97.7% | 2 | **838 ms** | 2,070 ms | 29,931 |
| 2 | `phi3:mini` (3.8B) | **79.0%** (162/205) | 72.9–84.0% | 7 | 2,748 ms | 4,941 ms | 34,915 |

| Category | llama3.2 | phi3:mini |
|---|---|---|
| grounded_qa | 100% | 96% |
| abstention | 100% | 100% |
| structured_output | **100%** | **3.3%** |
| instruction_following | 100% | 95% |
| reasoning | 70% | 80% |
| extraction | 100% | 84% |

**llama3.2 is significantly better overall** (two-proportion z-test, p < 0.0001), and it is 3.3× faster. The more useful finding is *where* the gap comes from:

| Comparison | llama3.2 | phi3:mini | p-value | Verdict |
|---|---|---|---|---|
| All 41 questions (strict JSON) | 95.6% | 79.0% | < 0.0001 | significant |
| JSON checks accept code fences | 95.6% | 90.7% | 0.050 | borderline |
| Excluding structured output | 94.9% | 92.0% | 0.28 | not significant |
| Reasoning only | 70% | 80% | 0.37 | not significant |

All p-values in this table come from the two-proportion z-test over every answer.

- **The headline gap is mostly a formatting habit.** phi3 wrapped almost every JSON answer in ```` ```json ```` fences, which strict parsing rejects. With fences allowed (`allow_code_fences`), its JSON score goes from 3.3% to 83%. Outside structured output, the two models are statistically indistinguishable on this set. If your app strips code fences or uses a JSON mode, phi3 is much closer than the headline suggests.
- **phi3 still produced some broken JSON.** Even inside the fences, one question produced invalid values such as `"year": 2 end` on 4 of 5 attempts.
- **phi3 corrupts copied text.** Asked for an email address in the context, it returned `billing@acme-exampleterm.com` on 4 of 5 attempts. llama3.2 got it right every time.
- **llama3.2 is consistently wrong on one sum.** It priced an 800-rupee shirt at 25% off as **625** on all 5 attempts, and gave 15:15 instead of 17:15 for a train arrival on 3 of 5. Consistent errors don't show up as flaky; only the pass rate catches them.
- **phi3 wins on reasoning, but not significantly.** 80% vs 70% with 30 answers each gives p = 0.37 (Fisher's exact test: 0.55). With this sample, it could be noise.
- **The benchmark found a bug in the tool.** llama3.2's refusal *"I couldn't determine the answer"* wasn't recognised by the abstention check. The phrasing was added, and the stored answers were re-scored without new model calls. Only those 2 results changed, raising llama3.2 from 94.6% to 95.6%.

Reproduce the run:

```bash
python -m app.cli benchmark -d datasets/bench/cases.jsonl -m ollama:llama3.2 ollama:phi3:mini \
    --prompt prompts/v3.txt -n 5 -j 2 --run-prefix bench-v3
```

Raw results are in [`docs/results/`](docs/results/): the leaderboard as JSON and Markdown, and all 410 answers with their scores, so every number above can be checked.

These are two small models on 41 hand-written questions, run once on one machine. Treat them as a demonstration of the method, not a general ranking.

## Prompt regression: phi3:mini, prompt v1 vs v2

A first real-model run used `phi3:mini` (3.8B parameters) running locally through Ollama, on the 8 questions in `datasets/live`, with 3 attempts per question. The two prompts differ by one instruction: [v2](prompts/v2.txt) asks for "one short sentence".

```bash
python -m app.cli run -d datasets/live/cases.jsonl -p ollama -m phi3:mini --prompt prompts/v1.txt -n 3 -j 2 --run-id phi3-v1
python -m app.cli run -d datasets/live/cases.jsonl -p ollama -m phi3:mini --prompt prompts/v2.txt -n 3 -j 2 --run-id phi3-v2
python -m app.cli gate -b phi3-v1 -c phi3-v2
```

| | Prompt v1 | Prompt v2 ("one short sentence") |
|---|---|---|
| Pass rate | **91.7%** (22/24), 95% CI 74.2–97.7% | **75.0%** (18/24), 95% CI 55.1–88.0% |
| Model latency | 1,626 ms avg, 3,561 ms p95 | 1,084 ms avg, 3,081 ms p95 |
| Tokens | 2,255 | 2,278 |

Per question:

| Case | What it tests | v1 | v2 |
|---|---|---|---|
| live-001 | Capital of France, grounded in context | 3/3 | 3/3 |
| live-002 | Author of Hamlet, similarity to reference | 3/3 | 3/3 |
| live-003 | Days in a week, regex | 3/3 | 3/3 |
| live-004 | What Python is, grounded in context | 3/3 | 3/3 |
| live-005 | JSON output with a schema | 3/3 | **0/3** |
| live-006 | Abstains when the context lacks the answer | 3/3 | 3/3 |
| live-007 | Mars population, answer from context | **1/3** (flaky) | 3/3 |
| live-008 | The Red Planet, similarity to reference | 3/3 | **0/3** |

What the runs showed:

- **The shorter prompt broke structured output.** Under v2, phi3 wrapped its JSON in ```` ```json ```` code fences on every attempt, so `live-005` failed `valid_json` all 3 times. This is exactly the kind of prompt regression the tool exists to catch.
- **The model is flaky on the v1 prompt.** Given "No humans currently live there", phi3 still said *"I cannot determine the population of Mars"* on 2 of 3 attempts. A single run would have shown either a pass or a fail and hidden the variance.
- **Lexical similarity penalises terse correct answers.** Under v2, phi3 answered just *"Mars"* to `live-008`. That's correct and passes the keyword check, but scores 0.40 token F1 against the reference sentence, below the 0.5 threshold. A lower threshold or an embedding-based check would accept it.
- **The default gate catches it, the statistical gate needs more samples.** `gate` in the default `--fail-on any` mode fails v2. With `--fail-on significant` it passes, because with 3 attempts a 3/3 → 0/3 drop gives p = 0.10. Use `-n 5` or more when gating on significance.
- **It found a bug in the tool.** phi3 refused with *"Cannot determine it."*, a wording the abstention check did not recognise. The check was widened and these real answers became tests. The v2 numbers above are re-scored with the fixed check on the same stored answers. Before the fix, v2 showed 70.8%.

These are small samples from one run on one machine. Treat them as an illustration of the workflow, not a benchmark of phi3.

## Deployment: a read-only public demo

The project can be published as a **read-only demo** in two ways. Both show the same dashboard, preloaded with [`demo/seed.json`](demo/seed.json), a snapshot of the real llama3.2 vs phi3:mini runs, plus clearly labelled *simulated* monitoring traffic. In both, the dashboard hides the run form, shows a banner explaining the demo, and opens on the Models tab.

### Static site (free, recommended)

```bash
python -m app.static_site --out site        # then: python -m http.server -d site 8080
```

The exporter starts the API in demo mode in-process, saves every response the dashboard can ask for as a file (every run, every run-vs-run comparison, the leaderboards, the monitor and the HTML reports), and marks the copied dashboard as static. The dashboard then reads those files instead of calling a server. The result is about 0.7 MB of plain files that any static host can serve, loads instantly, and cannot be changed by visitors. The live monitor's window is fixed at 100 events.

Deploy it to a free [Hugging Face static Space](https://huggingface.co/docs/hub/spaces-sdks-static). The [live demo](https://huggingface.co/spaces/krishnareddy07/llm-checkpoint) was published this way:

```bash
hf auth login                                        # once
scripts/deploy_huggingface.sh <hf-username>/llm-checkpoint
```

The script builds the site, creates the Space if needed (public, static), and uploads it with its own README from [`deploy/huggingface/README.md`](deploy/huggingface/README.md). The same `site/` folder also works on GitHub Pages or any web server.

### Server (Docker)

With `DEMO_MODE=true`, the full API refuses every request that would change data (`403`) and loads the same snapshot on startup:

```bash
docker build -t llm-checkpoint .
docker run --rm -p 7860:7860 llm-checkpoint        # http://localhost:7860
```

The image runs as a non-root user on port 7860 with a health check. Note that Hugging Face Docker Spaces need a paid plan; other container hosts work on their free tiers.

### Refreshing the demo data

```bash
python -m app.demo export <run_id> [<run_id> ...]   # writes demo/seed.json from your local runs
```

Model calls do not run in either demo: the models ran locally through Ollama, and free hosting cannot serve them. The demo shows those saved results.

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
| `length` | the word count is within limits | `min_words`, `max_words` |

Set `"allow_code_fences": true` on a case to let `valid_json`, `required_fields` and `schema_compliance` accept JSON wrapped in a Markdown code fence. Set `"category"` to group results by skill.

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
| `datasets/bench` | 41 categorised questions: for model benchmarks |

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
| `DEMO_MODE` | `false` | Read-only public demo; loads `demo/seed.json` on startup |
| `REPO_URL` | — | Link shown in the demo banner |

## API

| Method & path | Purpose |
|---|---|
| `GET /` | Dashboard |
| `GET /config` | Whether this deployment is a read-only demo |
| `POST /evaluate` | Grade one response |
| `POST /runs` | Run a dataset (replay, or live with `provider`, `prompt`, `repeats`) |
| `GET /runs`, `GET /runs/{id}`, `DELETE /runs/{id}` | Runs |
| `GET /runs/{id}/regressions/{baseline}` | Regression report |
| `GET /runs/{id}/gate/{baseline}` | Gate decision |
| `GET /runs/{id}/report.html`, `GET /runs/{id}/compare/{baseline}.html` | HTML reports |
| `GET /datasets` | Available datasets, prompts and providers |
| `GET /benchmarks?dataset=…`, `GET /benchmarks.html?dataset=…`, `GET /benchmarks/datasets` | Model leaderboard for a dataset |
| `POST /monitor/events`, `GET /monitor/stats`, `GET /monitor/apps` | Live monitoring |

`POST /runs` only accepts dataset and prompt paths inside `datasets/` and `prompts/`.

## Project structure

```
app/
├── main.py               # FastAPI app: runs, gate, reports, monitoring, dashboard
├── cli.py                # run · compare · gate · report · list-runs · serve · simulate · benchmark
├── runner.py             # live/replay engine: repeats, concurrency, cost, judge
├── benchmark.py          # multi-model leaderboard and pairwise significance tests
├── evaluator.py          # the 10 deterministic checks
├── stats.py              # Wilson interval, Fisher exact, two-proportion z-test
├── storage.py            # SQLite persistence, migrations, statistical comparison
├── gate.py               # CI quality-gate rules
├── monitor.py            # live grading, rolling window, alerts, webhook
├── client.py             # drop-in client for production apps
├── demo.py               # read-only demo mode: seed loading and export
├── static_site.py        # exports the demo as a static website
├── provider.py           # provider interface, Mock, Ollama, OpenAI-compatible, judge
├── anthropic_provider.py # Claude via the official SDK (optional)
├── prompts.py            # versioned prompt templates
├── reports.py            # HTML and Markdown reports
├── dataset.py            # JSONL loader
├── schemas.py            # Pydantic models
└── static/dashboard.html # dashboard (vanilla JS + SVG, no external assets)
datasets/{v1,v2,live,bench}/    prompts/{v1,v2,v3}.txt    tests/    docs/    .github/workflows/ci.yml
demo/seed.json    Dockerfile    scripts/deploy_huggingface.sh    deploy/huggingface/README.md
```

## Known limitations

- **Checks are not fact-checking.** Keywords, similarity and groundedness are lexical. A wrong claim built from the right words can pass.
- **Similarity is lexical**, so synonyms are not recognised. An embedding-based check would catch paraphrases.
- **Groundedness is a heuristic** based on term overlap, not entailment.
- **Judge scores are estimates** from another model, not ground truth.
- **Statistics need samples.** Use `--repeats 5` or more for meaningful per-case significance. One attempt per case gives a plain PASS/FAIL comparison.
- **SQLite and a single process.** Fine for a team tool or CI. A large production monitoring deployment would want Postgres and a queue.
- **No authentication on the API.** Run it on a private network or behind a reverse proxy with auth. For public hosting, use `DEMO_MODE=true`, which makes it read-only.

## License

MIT — see [LICENSE](LICENSE).
