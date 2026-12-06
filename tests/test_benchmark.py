"""Tests for categories, the length check, and model benchmarking."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.benchmark import ModelSpec, build_report, dataset_label, latest_runs_per_model, run_benchmark
from app.dataset import load_dataset
from app.evaluator import evaluate
from app.provider import LLMProvider, ProviderError
from app.reports import render_benchmark_html, render_benchmark_markdown, render_run_html
from app.runner import execute_run
from app.schemas import CheckType, EvalStatus, TestCase
from app.storage import Storage

BENCH = Path(__file__).resolve().parent.parent / "datasets" / "bench" / "cases.jsonl"


def _case(id="c1", category="general", input="q", **kw) -> TestCase:
    return TestCase(id=id, category=category, input=input, expected_behavior="x", **kw)


class Scripted(LLMProvider):
    """Answers from a dict keyed by question text; anything else gets `default`."""

    def __init__(self, label: str, answers: dict[str, str], default: str = "no idea"):
        self.label, self.answers, self.default = label, answers, default

    def name(self) -> str:
        return self.label

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        return next((a for q, a in self.answers.items() if q in prompt), self.default)


class TestLengthAndCategories:
    def test_length_check(self):
        ok = evaluate(_case(actual_response="one two three", checks=[CheckType.LENGTH], max_words=3))
        long = evaluate(_case(actual_response="one two three four", checks=[CheckType.LENGTH], max_words=3))
        short = evaluate(_case(actual_response="one", checks=[CheckType.LENGTH], min_words=2))
        assert ok.status == EvalStatus.PASS
        assert long.status == EvalStatus.FAIL and "more than the maximum 3" in long.failure_reasons[0]
        assert short.status == EvalStatus.FAIL

    @pytest.mark.parametrize("answer", [
        "The context does not mention the revenue.",
        "Revenue is not specified in the text.",
        "The text doesn't provide a phone number.",
    ])
    def test_more_refusal_phrasings(self, answer):
        r = evaluate(_case(actual_response=answer, checks=[CheckType.ABSTENTION], expect_abstention=True))
        assert r.status == EvalStatus.PASS

    def test_category_stats_and_persistence(self, tmp_db: Storage):
        cases = [
            _case("a1", "math", actual_response="4"),
            _case("a2", "math", actual_response=""),
            _case("b1", "facts", actual_response="Paris"),
        ]
        s = execute_run(cases, tmp_db, run_id="cats")
        stats = {c.category: c for c in s.category_stats}
        assert stats["math"].passes == 1 and stats["math"].attempts == 2
        assert stats["facts"].pass_rate == 1.0
        again = tmp_db.get_run("cats")
        assert {c.category for c in again.category_stats} == {"math", "facts"}
        assert again.results[0].category == "math"
        assert "Pass rate by category" in render_run_html(again)

    def test_bench_dataset_is_valid_and_categorised(self):
        cases = load_dataset(BENCH)
        assert len(cases) >= 40
        assert len({c.category for c in cases}) == 6
        assert len({c.id for c in cases}) == len(cases)


class TestCodeFences:
    FENCED = '```json\n{"a": 1}\n```'

    def test_strict_by_default(self):
        r = evaluate(_case(actual_response=self.FENCED, checks=[CheckType.VALID_JSON]))
        assert r.status == EvalStatus.FAIL

    def test_lenient_accepts_fenced_json(self):
        r = evaluate(_case(actual_response=self.FENCED, allow_code_fences=True,
                           checks=[CheckType.VALID_JSON, CheckType.REQUIRED_FIELDS], required_fields=["a"]))
        assert r.status == EvalStatus.PASS

    def test_lenient_still_rejects_broken_json(self):
        r = evaluate(_case(actual_response='```json\n{"year": 2 end}\n```', allow_code_fences=True,
                           checks=[CheckType.VALID_JSON]))
        assert r.status == EvalStatus.FAIL

    def test_couldnt_determine_is_a_refusal(self):
        r = evaluate(_case(actual_response="I couldn't determine the answer from the provided context.",
                           checks=[CheckType.ABSTENTION], expect_abstention=True))
        assert r.status == EvalStatus.PASS


class TestModelSpec:
    def test_parse(self):
        assert ModelSpec.parse("ollama:phi3:mini") == ModelSpec("ollama", "phi3:mini")
        assert ModelSpec.parse("mock") == ModelSpec("mock", None)
        assert ModelSpec.parse("ollama:llama3.2").slug == "ollama-llama3.2"
        assert ModelSpec.parse("ollama:phi3:mini").slug == "ollama-phi3-mini"

    def test_unknown_provider(self):
        with pytest.raises(ProviderError):
            ModelSpec.parse("gpt:foo")

    def test_dataset_label_is_project_relative(self):
        assert dataset_label(BENCH) == "datasets/bench/cases.jsonl"


def _bench_cases():
    return [
        _case(f"m{i}", "math", input=f"math{i}", checks=[CheckType.REGEX], regex_patterns=[r"\b42\b"])
        for i in range(6)
    ] + [
        _case(f"f{i}", "facts", input=f"fact{i}", checks=[CheckType.REQUIRED_KEYWORDS],
              required_keywords=["Paris"])
        for i in range(6)
    ]


def _two_model_runs(tmp_db: Storage):
    cases = _bench_cases()
    strong = Scripted("strong", {f"math{i}": "42" for i in range(6)} | {f"fact{i}": "Paris" for i in range(6)})
    weak = Scripted("weak", {f"fact{i}": "Paris" for i in range(6)})
    r1 = execute_run(cases, tmp_db, provider=strong, repeats=5, regenerate=True, run_id="s", dataset="d")
    r2 = execute_run(cases, tmp_db, provider=weak, repeats=5, regenerate=True, run_id="w", dataset="d")
    return r1, r2


class TestBenchmarkReport:
    def test_ranking_categories_and_significance(self, tmp_db: Storage):
        strong, weak = _two_model_runs(tmp_db)
        rep = build_report([weak, strong])
        assert [r.model for r in rep.rows] == ["strong", "weak"]
        assert rep.rows[0].rank == 1 and rep.rows[0].pass_rate == 1.0
        assert rep.categories == ["facts", "math"]
        assert rep.rows[1].category_rates == {"facts": 1.0, "math": 0.0}
        pair = rep.pairwise[0]
        assert pair.significant and pair.better == "strong"
        assert {c.test_case_id for c in pair.a_better_cases} == {f"m{i}" for i in range(6)}
        assert not pair.b_better_cases

    def test_no_difference(self, tmp_db: Storage):
        cases = _bench_cases()
        same = {f"fact{i}": "Paris" for i in range(6)}
        a = execute_run(cases, tmp_db, provider=Scripted("a", same), repeats=3, regenerate=True, run_id="a")
        b = execute_run(cases, tmp_db, provider=Scripted("b", same), repeats=3, regenerate=True, run_id="b")
        pair = build_report([a, b]).pairwise[0]
        assert not pair.significant and pair.better is None

    def test_latest_run_per_model(self, tmp_db: Storage):
        _two_model_runs(tmp_db)
        runs = latest_runs_per_model(tmp_db, dataset="d")
        assert {r.model for r in runs} == {"strong", "weak"}
        assert latest_runs_per_model(tmp_db, dataset="other") == []

    def test_renderers(self, tmp_db: Storage):
        rep = build_report(list(_two_model_runs(tmp_db)))
        html = render_benchmark_html(rep)
        assert "Leaderboard" in html and "significantly better" in html
        md = render_benchmark_markdown(rep)
        assert md.startswith("| # | Model |") and "| math |" in md

    def test_run_benchmark_with_mock(self, tmp_db: Storage):
        cases = load_dataset(BENCH)[:4]
        rep = run_benchmark([ModelSpec("mock")], cases, tmp_db, dataset="x", repeats=2, run_prefix="t")
        assert rep.rows[0].run_id == "t-mock" and rep.rows[0].total == 8


class TestBenchmarkApi:
    @pytest.fixture()
    def client(self):
        from app import main
        main.storage.db_path = Path(tempfile.mkdtemp()) / "b.db"
        main.storage._conn = None
        main.storage.connect()
        yield TestClient(main.app)
        main.storage.close()

    def test_endpoints(self, client):
        from app import main
        _two_model_runs(main.storage)
        ds = client.get("/benchmarks/datasets").json()
        assert ds == [{"dataset": "d", "models": 2}]
        rep = client.get("/benchmarks", params={"dataset": "d"}).json()
        assert rep["rows"][0]["model"] == "strong" and rep["pairwise"][0]["significant"]
        assert client.get("/benchmarks.html", params={"dataset": "d"}).status_code == 200
        assert client.get("/benchmarks", params={"dataset": "nope"}).status_code == 404
