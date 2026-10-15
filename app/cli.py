"""
CLI for LLM Checkpoint.

Provides commands for running evaluations, comparing runs, and generating
reports from the terminal.

Usage
-----
    python -m app.cli run --dataset datasets/v1/cases.jsonl
    python -m app.cli compare --baseline <run_id> --current <run_id>
    python -m app.cli list-runs
    python -m app.cli report --run <run_id>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.dataset import load_dataset
from app.runner import execute_run
from app.storage import Storage

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _get_storage() -> Storage:
    db_path = os.getenv("DATABASE_PATH", "data/llm_checkpoint.db")
    s = Storage(db_path=db_path)
    s.connect()
    return s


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

        summary = execute_run(cases, storage, run_id=args.run_id or None)

        print(f"\n{'='*60}")
        print(f"Run ID        : {summary.run_id}")
        print(f"Prompt Version: {summary.prompt_version}")
        print(f"Model         : {summary.model}")
        print(f"Total         : {summary.total}")
        print(f"Passed        : {summary.passed}")
        print(f"Failed        : {summary.failed}")
        print(f"Errors        : {summary.errors}")
        print(f"Pass Rate     : {summary.pass_rate * 100:.1f}%")
        print(f"Avg Duration  : {summary.avg_duration_ms:.2f} ms")
        print(f"{'='*60}")

        if summary.failed > 0:
            print("\nFailed cases:")
            for r in summary.results:
                if r.status.value != "pass":
                    reasons = "; ".join(r.failure_reasons) if r.failure_reasons else "unknown"
                    print(f"  ✗ {r.test_case_id}: {reasons}")

    finally:
        storage.close()


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare two runs for regressions."""
    storage = _get_storage()
    try:
        report = storage.compare_runs(args.baseline, args.current)

        print(f"\n{'='*60}")
        print(f"Regression Report")
        print(f"Baseline : {report.baseline_run_id}")
        print(f"Current  : {report.current_run_id}")
        print(f"{'='*60}")

        if report.regressions:
            print(f"\n⚠ Regressions ({len(report.regressions)}):")
            for item in report.regressions:
                reasons = "; ".join(item.failure_reasons) if item.failure_reasons else ""
                print(f"  ✗ {item.test_case_id}: {item.baseline_status.value} → {item.current_status.value} {reasons}")

        if report.resolved:
            print(f"\n✓ Resolved ({len(report.resolved)}):")
            for item in report.resolved:
                print(f"  ✓ {item.test_case_id}: {item.baseline_status.value} → {item.current_status.value}")

        print(f"\nUnchanged pass : {report.unchanged_pass}")
        print(f"Unchanged fail : {report.unchanged_fail}")
        print(f"{'='*60}")

        # Export report to JSON
        if args.output:
            outpath = Path(args.output)
            outpath.parent.mkdir(parents=True, exist_ok=True)
            with outpath.open("w") as f:
                json.dump(report.model_dump(), f, indent=2)
            print(f"\nReport saved to {outpath}")

    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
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

        print(f"\n{'Run ID':<14} {'Version':<10} {'Model':<10} {'Pass':<6} {'Fail':<6} {'Rate':<8} {'Timestamp'}")
        print("-" * 80)
        for run in runs:
            print(
                f"{run.run_id:<14} {run.prompt_version:<10} {run.model:<10} "
                f"{run.passed:<6} {run.failed:<6} {run.pass_rate*100:>5.1f}%  {run.timestamp}"
            )
    finally:
        storage.close()


def cmd_report(args: argparse.Namespace) -> None:
    """Print a detailed report for a specific run."""
    storage = _get_storage()
    try:
        run = storage.get_run(args.run_id)
        if run is None:
            print(f"Run not found: {args.run_id}", file=sys.stderr)
            sys.exit(1)

        report_data = {
            "run_id": run.run_id,
            "prompt_version": run.prompt_version,
            "model": run.model,
            "total": run.total,
            "passed": run.passed,
            "failed": run.failed,
            "errors": run.errors,
            "pass_rate": run.pass_rate,
            "avg_duration_ms": run.avg_duration_ms,
            "failure_categories": {},
            "results": [],
        }

        # Aggregate failure categories
        for r in run.results:
            for reason in r.failure_reasons:
                category = reason.split(":")[0] if ":" in reason else reason
                report_data["failure_categories"][category] = (
                    report_data["failure_categories"].get(category, 0) + 1
                )
            report_data["results"].append(r.model_dump())

        if args.output:
            outpath = Path(args.output)
            outpath.parent.mkdir(parents=True, exist_ok=True)
            with outpath.open("w") as f:
                json.dump(report_data, f, indent=2, default=str)
            print(f"Report saved to {outpath}")
        else:
            print(json.dumps(report_data, indent=2, default=str))

    finally:
        storage.close()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-checkpoint",
        description="LLM Checkpoint — AI Response Testing & Regression Framework",
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # run
    p_run = sub.add_parser("run", help="Run evaluation on a dataset")
    p_run.add_argument(
        "--dataset", "-d", required=True, help="Path to JSONL dataset file"
    )
    p_run.add_argument(
        "--run-id", default=None, help="Custom run ID (auto-generated if omitted)"
    )

    # compare
    p_cmp = sub.add_parser("compare", help="Compare two runs for regressions")
    p_cmp.add_argument("--baseline", "-b", required=True, help="Baseline run ID")
    p_cmp.add_argument("--current", "-c", required=True, help="Current run ID")
    p_cmp.add_argument("--output", "-o", default=None, help="Output JSON file path")

    # list-runs
    sub.add_parser("list-runs", help="List all evaluation runs")

    # report
    p_rep = sub.add_parser("report", help="Generate a report for a run")
    p_rep.add_argument("--run-id", "-r", required=True, help="Run ID")
    p_rep.add_argument("--output", "-o", default=None, help="Output JSON file path")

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
        "list-runs": cmd_list_runs,
        "report": cmd_report,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
