"""
CLI for LLM Checkpoint.

Usage
-----
    # Replay stored responses (offline, deterministic)
    llm-checkpoint run --dataset datasets/v1/cases.jsonl --run-id run-v1

    # Live: call a model through a prompt template, 5 attempts per case
    llm-checkpoint run -d datasets/live/cases.jsonl --provider ollama \\
        --prompt prompts/v1.txt --repeats 5 --run-id live-v1

    llm-checkpoint compare --baseline run-v1 --current run-v2 --html reports/cmp.html
    llm-checkpoint gate --baseline live-v1 --current live-v2 --fail-on significant
    llm-checkpoint report --run-id run-v1 --format html -o reports/run-v1.html
    llm-checkpoint list-runs
    llm-checkpoint serve                     # API + dashboard
    llm-checkpoint simulate --events 300     # demo live traffic for the monitor
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.benchmark import ModelSpec, dataset_label, run_benchmark
from app.dataset import load_dataset
from app.gate import evaluate_gate
from app.prompts import PromptTemplate
from app.provider import PROVIDER_NAMES, ProviderError, get_provider
from app.reports import (
    render_benchmark_html,
    render_benchmark_markdown,
    render_compare_html,
    render_gate_markdown,
    render_run_html,
)
from app.runner import Pricing, execute_run
from app.schemas import EvalStatus, RegressionReport
from app.storage import Storage

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "WARNING"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

LINE = "=" * 64


def _get_storage() -> Storage:
    db_path = os.getenv("DATABASE_PATH", "data/llm_checkpoint.db")
    s = Storage(db_path=db_path)
    s.connect()
    return s


def _write(path: str, content: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    print(f"Saved {out}")


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> None:
    """Run evaluation on a dataset."""
    storage = _get_storage()
    try:
        cases = load_dataset(args.dataset)
        if not cases:
            print("No test cases found in dataset.")
            return

        try:
            provider = (
                get_provider(args.provider, model=args.model, flakiness=args.flakiness, seed=args.seed)
                if args.provider else None
            )
            judge = get_provider(args.judge, model=args.judge_model) if args.judge else None
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
        prompt = PromptTemplate.load(args.prompt) if args.prompt else None
        pricing = (
            Pricing(args.price_in, args.price_out)
            if args.price_in is not None and args.price_out is not None else None
        )

        summary = execute_run(
            cases,
            storage,
            provider=provider,
            run_id=args.run_id or None,
            repeats=args.repeats,
            prompt=prompt,
            regenerate=provider is not None and not args.only_missing,
            concurrency=args.concurrency,
            pricing=pricing,
            judge=judge,
            judge_min_score=args.judge_min_score,
            dataset=dataset_label(args.dataset),
        )

        print(f"\n{LINE}")
        print(f"Run ID        : {summary.run_id}")
        print(f"Prompt Version: {summary.prompt_version}")
        print(f"Model         : {summary.model}")
        if summary.repeats > 1:
            print(f"Repeats       : {summary.repeats} per case")
        print(f"Total         : {summary.total}")
        print(f"Passed        : {summary.passed}")
        print(f"Failed        : {summary.failed}")
        print(f"Errors        : {summary.errors}")
        print(
            f"Pass Rate     : {summary.pass_rate * 100:.1f}%  "
            f"(95% CI {_pct(summary.pass_rate_ci_low)}–{_pct(summary.pass_rate_ci_high)})"
        )
        print(f"Avg Duration  : {summary.avg_duration_ms:.2f} ms (checks)")
        if summary.avg_generation_ms is not None:
            print(f"Model Latency : {summary.avg_generation_ms:.0f} ms avg, "
                  f"{summary.p95_generation_ms:.0f} ms p95")
        if summary.total_tokens is not None:
            print(f"Tokens        : {summary.total_tokens:,}")
        if summary.total_cost_usd is not None:
            print(f"Cost          : ${summary.total_cost_usd:.4f}")
        print(LINE)

        if summary.flaky_cases:
            print("\nFlaky cases (passed on some attempts, failed on others):")
            for c in summary.case_stats:
                if c.flaky:
                    print(f"  ~ {c.test_case_id}: {c.passes}/{c.attempts} passed")

        failed = [r for r in summary.results if r.status != EvalStatus.PASS]
        if failed:
            print("\nFailed cases:")
            stats = {c.test_case_id: c for c in summary.case_stats}
            shown: set[str] = set()
            for r in failed:
                if r.test_case_id in shown:
                    continue
                shown.add(r.test_case_id)
                reasons = "; ".join(r.failure_reasons) if r.failure_reasons else "unknown"
                c = stats[r.test_case_id]
                count = f" ({c.attempts - c.passes}/{c.attempts} attempts)" if c.attempts > 1 else ""
                print(f"  ✗ {r.test_case_id}{count}: {reasons}")

        if args.html:
            _write(args.html, render_run_html(summary))
    finally:
        storage.close()


def _print_report(report: RegressionReport) -> None:
    print(f"\n{LINE}")
    print("Regression Report")
    print(f"Baseline : {report.baseline_run_id}  ({_pct(report.baseline_pass_rate)})")
    print(f"Current  : {report.current_run_id}  ({_pct(report.current_pass_rate)})")
    if report.overall_p_value is not None:
        print(f"Overall  : {(report.pass_rate_delta or 0) * 100:+.1f} pts, p={report.overall_p_value:.3f}")
    print(LINE)

    if report.regressions:
        print(f"\n⚠ Regressions ({len(report.regressions)}):")
        for item in report.regressions:
            reasons = "; ".join(item.failure_reasons) if item.failure_reasons else ""
            if item.significant is None:
                print(f"  ✗ {item.test_case_id}: {item.baseline_status.value} → "
                      f"{item.current_status.value} {reasons}")
            else:
                tag = "significant" if item.significant else "likely noise"
                print(f"  ✗ {item.test_case_id}: {_pct(item.baseline_pass_rate)} → "
                      f"{_pct(item.current_pass_rate)} [{tag}, p={item.p_value:.3f}] {reasons}")

    if report.resolved:
        print(f"\n✓ Resolved ({len(report.resolved)}):")
        for item in report.resolved:
            print(f"  ✓ {item.test_case_id}: {item.baseline_status.value} → {item.current_status.value}")

    if report.new_flaky:
        print(f"\n~ Newly flaky: {', '.join(report.new_flaky)}")

    print(f"\nUnchanged pass : {report.unchanged_pass}")
    print(f"Unchanged fail : {report.unchanged_fail}")
    print(LINE)


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare two runs for regressions."""
    storage = _get_storage()
    try:
        report = storage.compare_runs(args.baseline, args.current, alpha=args.alpha)
        _print_report(report)
        if args.output:
            _write(args.output, json.dumps(report.model_dump(mode="json"), indent=2))
        if args.html:
            _write(args.html, render_compare_html(report))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        storage.close()


def cmd_gate(args: argparse.Namespace) -> None:
    """Fail (exit 1) when the current run is worse than the baseline."""
    storage = _get_storage()
    try:
        try:
            report = storage.compare_runs(args.baseline, args.current, alpha=args.alpha)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
        current = storage.get_run(args.current)
        assert current is not None
        gate = evaluate_gate(
            report,
            current,
            max_regressions=args.max_regressions,
            fail_on=args.fail_on,
            min_pass_rate=args.min_pass_rate,
            max_pass_rate_drop=args.max_drop,
            max_new_flaky=args.max_new_flaky,
        )
        _print_report(report)
        print("\n✅ GATE PASSED" if gate.passed else "\n❌ GATE FAILED")
        for reason in gate.reasons:
            print(f"   - {reason}")

        markdown = render_gate_markdown(gate)
        summary_file = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_file:
            with open(summary_file, "a", encoding="utf-8") as fh:
                fh.write(markdown)
        if args.markdown:
            _write(args.markdown, markdown)
        if args.html:
            _write(args.html, render_compare_html(report, gate))
        if args.output:
            _write(args.output, json.dumps(gate.model_dump(mode="json"), indent=2))
        sys.exit(0 if gate.passed else 1)
    finally:
        storage.close()


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run several models on one dataset and rank them."""
    storage = _get_storage()
    try:
        try:
            specs = [ModelSpec.parse(m) for m in args.models]
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
        cases = load_dataset(args.dataset)
        prompt = PromptTemplate.load(args.prompt) if args.prompt else None
        pricing = (
            Pricing(args.price_in, args.price_out)
            if args.price_in is not None and args.price_out is not None else None
        )
        print(f"Benchmarking {len(specs)} model(s) on {len(cases)} cases × {args.repeats} attempts…")

        def done(summary) -> None:
            print(f"  ✓ {summary.model:<28} {summary.pass_rate * 100:5.1f}%  "
                  f"({summary.passed}/{summary.total})  run {summary.run_id}")

        try:
            report = run_benchmark(
                specs, cases, storage,
                dataset=dataset_label(args.dataset), prompt=prompt, repeats=args.repeats,
                concurrency=args.concurrency, run_prefix=args.run_prefix, pricing=pricing,
                alpha=args.alpha, on_model_done=done,
            )
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)

        print("\n" + render_benchmark_markdown(report))
        if args.html:
            _write(args.html, render_benchmark_html(report))
        if args.markdown:
            _write(args.markdown, render_benchmark_markdown(report))
        if args.output:
            _write(args.output, json.dumps(report.model_dump(mode="json"), indent=2))
    finally:
        storage.close()


def cmd_list_runs(args: argparse.Namespace) -> None:
    """List all evaluation runs."""
    storage = _get_storage()
    try:
        runs = storage.list_runs()
        if not runs:
            print("No runs found.")
            return

        print(f"\n{'Run ID':<16} {'Version':<8} {'Model':<22} {'Rep':<4} {'Pass':<6} {'Fail':<6} "
              f"{'Rate':<7} {'Flaky':<6} {'Timestamp'}")
        print("-" * 104)
        for run in runs:
            print(
                f"{run.run_id[:16]:<16} {run.prompt_version[:8]:<8} {run.model[:22]:<22} "
                f"{run.repeats:<4} {run.passed:<6} {run.failed:<6} {run.pass_rate*100:>5.1f}%  "
                f"{len(run.flaky_cases):<6} {run.timestamp[:19]}"
            )
    finally:
        storage.close()


def cmd_report(args: argparse.Namespace) -> None:
    """Print or save a detailed report for a specific run."""
    storage = _get_storage()
    try:
        run = storage.get_run(args.run_id)
        if run is None:
            print(f"Run not found: {args.run_id}", file=sys.stderr)
            sys.exit(1)

        if args.format == "html":
            html = render_run_html(run)
            if args.output:
                _write(args.output, html)
            else:
                print(html)
            return

        report_data = run.model_dump(mode="json")
        categories: dict[str, int] = {}
        for r in run.results:
            for reason in r.failure_reasons:
                category = reason.split(":")[0] if ":" in reason else reason
                categories[category] = categories.get(category, 0) + 1
        report_data["failure_categories"] = categories

        text = json.dumps(report_data, indent=2, default=str)
        if args.output:
            _write(args.output, text)
        else:
            print(text)
    finally:
        storage.close()


def cmd_serve(args: argparse.Namespace) -> None:
    """Start the API and dashboard."""
    import uvicorn

    print(f"Dashboard: http://{args.host}:{args.port}/   API docs: http://{args.host}:{args.port}/docs")
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


def cmd_simulate(args: argparse.Namespace) -> None:
    """Send simulated production traffic to the monitor (demo / load test).

    Quality is healthy at first, then degrades after --degrade-after events
    so the alert can be seen firing on the dashboard.
    """
    import random
    import time

    from app.client import CheckpointClient

    rng = random.Random(args.seed)
    client = CheckpointClient(args.url, app=args.app)
    good = [
        ("What is the capital of France?", "The capital of France is Paris.", ["Paris"]),
        ("What language is Django written in?", "Django is written in Python.", ["Python"]),
        ("How many days are in a week?", "There are 7 days in a week.", ["7"]),
    ]
    sent = failed = 0
    try:
        for i in range(args.events):
            degraded = i >= args.degrade_after
            question, answer, keywords = rng.choice(good)
            if rng.random() < (args.bad_rate if degraded else 0.03):
                answer = rng.choice(["", "I'm not sure about that.", "It depends on many factors."])
            latency = rng.gauss(900 if degraded else 450, 120)
            result = client.record(
                question, answer, latency_ms=max(50.0, latency), model="demo-model",
                checks=["non_empty", "abstention", "required_keywords"],
                required_keywords=keywords,
            )
            if result is None:
                print("Could not reach the API — is `llm-checkpoint serve` running?", file=sys.stderr)
                sys.exit(1)
            sent += 1
            failed += result["status"] != "pass"
            if args.delay:
                time.sleep(args.delay)
        stats = client.stats()
        print(f"Sent {sent} events ({failed} failed). Window pass rate: "
              f"{stats['pass_rate'] * 100:.1f}%  alert={'ON' if stats['alert'] else 'off'}")
        if stats["alert"]:
            print(f"  {stats['alert_reason']}")
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-checkpoint",
        description="LLM Checkpoint — AI Response Testing, Regression & Monitoring Framework",
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # run
    p_run = sub.add_parser("run", help="Run evaluation on a dataset")
    p_run.add_argument("--dataset", "-d", required=True, help="Path to JSONL dataset file")
    p_run.add_argument("--run-id", default=None, help="Custom run ID (auto-generated if omitted)")
    p_run.add_argument("--provider", "-p", choices=PROVIDER_NAMES, default=None,
                       help="Call a model live (default: replay stored responses)")
    p_run.add_argument("--model", "-m", default=None, help="Model name for the provider")
    p_run.add_argument("--prompt", default=None, help="Prompt template, e.g. prompts/v1.txt")
    p_run.add_argument("--repeats", "-n", type=int, default=1, help="Attempts per case (live mode)")
    p_run.add_argument("--concurrency", "-j", type=int, default=1, help="Parallel model calls")
    p_run.add_argument("--only-missing", action="store_true",
                       help="Only generate for cases without a stored response")
    p_run.add_argument("--flakiness", type=float, default=0.0,
                       help="Mock provider: share of calls that return a vague answer")
    p_run.add_argument("--seed", type=int, default=0, help="Mock provider random seed")
    p_run.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    p_run.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    p_run.add_argument("--judge", choices=PROVIDER_NAMES, default=None, help="LLM-as-judge provider")
    p_run.add_argument("--judge-model", default=None)
    p_run.add_argument("--judge-min-score", type=float, default=None,
                       help="Fail attempts whose average judge score is below this (1-5)")
    p_run.add_argument("--html", default=None, help="Also write an HTML report here")

    # compare
    p_cmp = sub.add_parser("compare", help="Compare two runs for regressions")
    p_cmp.add_argument("--baseline", "-b", required=True, help="Baseline run ID")
    p_cmp.add_argument("--current", "-c", required=True, help="Current run ID")
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    p_cmp.add_argument("--output", "-o", default=None, help="Output JSON file path")
    p_cmp.add_argument("--html", default=None, help="Output HTML report path")

    # gate
    p_gate = sub.add_parser("gate", help="CI quality gate: exit 1 on regressions")
    p_gate.add_argument("--baseline", "-b", required=True)
    p_gate.add_argument("--current", "-c", required=True)
    p_gate.add_argument("--max-regressions", type=int, default=0)
    p_gate.add_argument("--fail-on", choices=["any", "significant"], default="any",
                        help="'significant' ignores per-case drops attributed to noise")
    p_gate.add_argument("--min-pass-rate", type=float, default=None, help="e.g. 0.9")
    p_gate.add_argument("--max-drop", type=float, default=None,
                        help="Maximum allowed pass-rate drop, e.g. 0.05")
    p_gate.add_argument("--max-new-flaky", type=int, default=None)
    p_gate.add_argument("--alpha", type=float, default=0.05)
    p_gate.add_argument("--markdown", default=None, help="Write a Markdown summary here")
    p_gate.add_argument("--html", default=None, help="Write an HTML report here")
    p_gate.add_argument("--output", "-o", default=None, help="Write the gate result as JSON")

    # benchmark
    p_b = sub.add_parser("benchmark", help="Run several models on one dataset and rank them")
    p_b.add_argument("--dataset", "-d", required=True)
    p_b.add_argument("--models", "-m", nargs="+", required=True,
                     help="provider:model, e.g. ollama:llama3.2 ollama:phi3:mini")
    p_b.add_argument("--prompt", default=None, help="Prompt template, e.g. prompts/v3.txt")
    p_b.add_argument("--repeats", "-n", type=int, default=3)
    p_b.add_argument("--concurrency", "-j", type=int, default=1)
    p_b.add_argument("--run-prefix", default="bench", help="Run IDs become <prefix>-<model>")
    p_b.add_argument("--alpha", type=float, default=0.05)
    p_b.add_argument("--price-in", type=float, default=None)
    p_b.add_argument("--price-out", type=float, default=None)
    p_b.add_argument("--html", default=None)
    p_b.add_argument("--markdown", default=None)
    p_b.add_argument("--output", "-o", default=None, help="Write the report as JSON")

    # list-runs
    sub.add_parser("list-runs", help="List all evaluation runs")

    # report
    p_rep = sub.add_parser("report", help="Generate a report for a run")
    p_rep.add_argument("--run-id", "-r", required=True, help="Run ID")
    p_rep.add_argument("--format", choices=["json", "html"], default="json")
    p_rep.add_argument("--output", "-o", default=None, help="Output file path")

    # serve
    p_srv = sub.add_parser("serve", help="Start the API and dashboard")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")

    # simulate
    p_sim = sub.add_parser("simulate", help="Send demo live traffic to the monitor")
    p_sim.add_argument("--url", default="http://127.0.0.1:8000")
    p_sim.add_argument("--app", default="demo-app")
    p_sim.add_argument("--events", type=int, default=200)
    p_sim.add_argument("--degrade-after", type=int, default=120)
    p_sim.add_argument("--bad-rate", type=float, default=0.4)
    p_sim.add_argument("--delay", type=float, default=0.0, help="Seconds between events")
    p_sim.add_argument("--seed", type=int, default=7)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "run": cmd_run,
        "compare": cmd_compare,
        "gate": cmd_gate,
        "benchmark": cmd_benchmark,
        "list-runs": cmd_list_runs,
        "report": cmd_report,
        "serve": cmd_serve,
        "simulate": cmd_simulate,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
