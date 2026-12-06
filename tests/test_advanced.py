"""Tests for the v0.2 features: live runs, repeats & statistics, new checks,
the CI gate, reports, the Claude provider, and real-time monitoring."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.anthropic_provider import AnthropicProvider
from app.evaluator import evaluate
from app.gate import evaluate_gate
from app.monitor import Monitor
from app.prompts import PromptTemplate
from app.provider import Generation, LLMProvider, MockProvider, get_provider
from app.reports import render_compare_html, render_gate_markdown, render_run_html
from app.runner import Pricing, execute_run
from app.schemas import CheckType, EvalStatus, MonitorEvent, TestCase
from app.stats import fisher_exact, two_proportion_z_test, wilson_interval
from app.storage import Storage


def _case(**kw) -> TestCase:
    base = dict(id="c1", input="What is the capital of France?", expected_behavior="Paris")
    base.update(kw)
    return TestCase(**base)


# ---------------------------------------------------------------- statistics

class TestStats:
    def test_wilson_bounds(self):
        lo, hi = wilson_interval(8, 10)
        assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
        assert wilson_interval(0, 0) == (0.0, 0.0)
        lo, hi = wilson_interval(10, 10)
        assert hi == 1.0 and lo > 0.6

    def test_fisher_identical_groups_not_significant(self):
        assert fisher_exact(5, 10, 5, 10) == pytest.approx(1.0)

    def test_fisher_large_drop_significant(self):
        assert fisher_exact(10, 10, 2, 10) < 0.01

    def test_fisher_single_sample_never_significant(self):
        assert fisher_exact(1, 1, 0, 1) == pytest.approx(1.0)

    def test_z_test(self):
        assert two_proportion_z_test(90, 100, 60, 100) < 0.001
        assert two_proportion_z_test(50, 100, 50, 100) == pytest.approx(1.0)


# ---------------------------------------------------------------- new checks

class TestNewChecks:
    def test_regex_pass_and_fail(self):
        ok = evaluate(_case(actual_response="There are 7 days.", checks=[CheckType.REGEX],
                            regex_patterns=[r"\b7\b"]))
        bad = evaluate(_case(actual_response="Many days.", checks=[CheckType.REGEX],
                             regex_patterns=[r"\b7\b"]))
        assert ok.status == EvalStatus.PASS and bad.status == EvalStatus.FAIL

    def test_invalid_regex_fails_cleanly(self):
        r = evaluate(_case(actual_response="x", checks=[CheckType.REGEX], regex_patterns=["("]))
        assert r.status == EvalStatus.FAIL
        assert "Invalid regex" in r.failure_reasons[0]

    def test_similarity(self):
        good = evaluate(_case(actual_response="Paris is the capital city of France.",
                              expected_response="The capital of France is Paris.",
                              checks=[CheckType.SIMILARITY]))
        bad = evaluate(_case(actual_response="Bananas are yellow fruit.",
                             expected_response="The capital of France is Paris.",
                             checks=[CheckType.SIMILARITY]))
        assert good.status == EvalStatus.PASS and good.checks[0].score > 0.6
        assert bad.status == EvalStatus.FAIL and bad.checks[0].score == 0.0

    def test_similarity_needs_reference(self):
        r = evaluate(_case(actual_response="Paris", checks=[CheckType.SIMILARITY]))
        assert r.status == EvalStatus.FAIL

    def test_groundedness(self):
        ctx = "France is a country in Western Europe. Its capital city is Paris."
        grounded = evaluate(_case(context=ctx, actual_response="The capital of France is Paris.",
                                  checks=[CheckType.GROUNDEDNESS]))
        invented = evaluate(_case(context=ctx,
                                  actual_response="Lyon hosts parliament since medieval monarchy.",
                                  checks=[CheckType.GROUNDEDNESS]))
        assert grounded.status == EvalStatus.PASS
        assert invented.status == EvalStatus.FAIL
        assert "unsupported terms" in invented.failure_reasons[0]

    @pytest.mark.parametrize("answer", [
        "Cannot determine it.",
        "I can't determine that from the text.",
        "The context does not contain the answer.",
    ])
    def test_abstention_phrasings_seen_from_real_models(self, answer):
        r = evaluate(_case(actual_response=answer, checks=[CheckType.ABSTENTION], expect_abstention=True))
        assert r.status == EvalStatus.PASS

    def test_response_recorded_in_trace(self):
        r = evaluate(_case(actual_response="hello"))
        assert r.response == "hello"


# ---------------------------------------------------------------- providers

class TestProviders:
    def test_mock_flakiness_is_reproducible(self):
        p1, p2 = MockProvider(flakiness=0.5, seed=1), MockProvider(flakiness=0.5, seed=1)
        seq1 = [p1.generate("capital of france") for _ in range(20)]
        seq2 = [p2.generate("capital of france") for _ in range(20)]
        assert seq1 == seq2
        assert MockProvider.VAGUE_ANSWER in seq1 and "The capital of France is Paris." in seq1

    def test_mock_zero_flakiness_is_stable(self):
        p = MockProvider()
        assert {p.generate("capital of france") for _ in range(10)} == {"The capital of France is Paris."}

    def test_get_provider_unknown(self):
        from app.provider import ProviderError
        with pytest.raises(ProviderError):
            get_provider("nope")

    def test_openai_requires_model(self, monkeypatch):
        from app.provider import OpenAICompatibleProvider, ProviderError
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        with pytest.raises(ProviderError):
            OpenAICompatibleProvider()

    def test_openai_parses_usage(self, monkeypatch):
        import httpx
        from app.provider import OpenAICompatibleProvider

        def fake_post(url, json, headers, timeout):
            assert url.endswith("/chat/completions")
            req = httpx.Request("POST", url)
            return httpx.Response(200, request=req, json={
                "model": "m1", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            })
        monkeypatch.setattr(httpx, "post", fake_post)
        g = OpenAICompatibleProvider(model="m1", api_key="k").complete("q")
        assert g.text == "hi" and g.token_usage == {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _fake_anthropic(stop_reason="end_turn", text="Paris.", model="claude-opus-5-5"):
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        model=model,
    )
    msgs, beta = _FakeMessages(resp), _FakeMessages(resp)
    client = SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=beta))
    return client, msgs, beta


class TestAnthropicProvider:
    def test_default_model_uses_fallbacks(self):
        client, msgs, beta = _fake_anthropic()
        g = AnthropicProvider(client=client, fallbacks=True).complete("q")
        assert g.text == "Paris." and g.input_tokens == 12 and g.served_model == "claude-opus-5-5"
        assert beta.calls and beta.calls[0]["fallbacks"] == "default"
        assert beta.calls[0]["model"] == "claude-opus-5-5"
        assert not msgs.calls

    def test_fallbacks_off(self):
        client, msgs, beta = _fake_anthropic()
        AnthropicProvider(client=client, fallbacks=False).complete("q")
        assert msgs.calls and not beta.calls

    def test_model_without_fallback_support_uses_plain_endpoint(self):
        client, msgs, beta = _fake_anthropic()
        AnthropicProvider(model="claude-haiku-5-5", client=client, fallbacks=True).complete("q")
        assert msgs.calls and not beta.calls

    def test_refusal_becomes_empty_answer(self):
        client, _, _ = _fake_anthropic(stop_reason="refusal", text="partial")
        g = AnthropicProvider(client=client, fallbacks=False).complete("q")
        assert g.text == "" and g.stop_reason == "refusal"


# ---------------------------------------------------------------- prompts

class TestPrompts:
    def test_render_and_version(self, tmp_path: Path):
        p = tmp_path / "v7.txt"
        p.write_text('Ctx: {context}\nQ: {input}\nReturn {"a": 1}')
        t = PromptTemplate.load(p)
        assert t.version == "v7" and len(t.fingerprint) == 10
        out = t.render(_case(context=None))
        assert "Ctx: (none)" in out and "capital of France" in out and '{"a": 1}' in out

    def test_template_needs_input(self, tmp_path: Path):
        p = tmp_path / "bad.txt"
        p.write_text("no placeholder")
        with pytest.raises(ValueError):
            PromptTemplate.load(p)


# ---------------------------------------------------------------- runner

class TestLiveRuns:
    def test_repeats_and_flaky_detection(self, tmp_db: Storage):
        cases = [_case(id="paris", checks=[CheckType.REQUIRED_KEYWORDS], required_keywords=["Paris"])]
        s = execute_run(cases, tmp_db, provider=MockProvider(flakiness=0.5, seed=2),
                        repeats=12, regenerate=True, run_id="flaky")
        assert s.total == 12 and s.repeats == 12
        assert s.flaky_cases == ["paris"]
        assert s.case_stats[0].attempts == 12 and 0 < s.case_stats[0].passes < 12
        assert s.pass_rate_ci_low < s.pass_rate < s.pass_rate_ci_high
        # persisted and reloaded with metadata
        again = tmp_db.get_run("flaky")
        assert again.flaky_cases == ["paris"] and again.repeats == 12 and len(again.results) == 12

    def test_concurrency_preserves_order(self, tmp_db: Storage):
        cases = [_case(id=f"c{i}") for i in range(6)]
        s = execute_run(cases, tmp_db, provider=MockProvider(), repeats=3, regenerate=True,
                        concurrency=4, run_id="conc")
        assert [(r.test_case_id, r.attempt) for r in s.results] == [
            (f"c{i}", a) for i in range(6) for a in range(3)
        ]

    def test_replay_ignores_repeats(self, tmp_db: Storage):
        s = execute_run([_case(actual_response="Paris")], tmp_db, repeats=5)
        assert s.total == 1 and s.repeats == 1

    def test_prompt_version_and_cost(self, tmp_db: Storage, tmp_path: Path):
        class Priced(LLMProvider):
            def name(self):
                return "priced"

            def generate(self, prompt, *, model=None):
                return "Paris"

            def complete(self, prompt, *, model=None):
                assert prompt.startswith("SYS")
                return Generation(text="Paris", latency_ms=10, input_tokens=1000, output_tokens=500,
                                  served_model="priced-1")

        tpl = tmp_path / "v9.txt"
        tpl.write_text("SYS {input}")
        s = execute_run([_case()], tmp_db, provider=Priced(), prompt=PromptTemplate.load(tpl),
                        regenerate=True, pricing=Pricing(2.0, 10.0), run_id="cost")
        assert s.prompt_version == "v9"
        assert s.total_tokens == 1500
        assert s.total_cost_usd == pytest.approx(0.002 + 0.005)
        assert s.results[0].served_model == "priced-1"

    def test_provider_error_recorded(self, tmp_db: Storage):
        class Broken(LLMProvider):
            def name(self):
                return "broken"

            def generate(self, prompt, *, model=None):
                raise RuntimeError("boom")

        s = execute_run([_case()], tmp_db, provider=Broken(), regenerate=True)
        assert s.errors == 1 and "boom" in s.results[0].failure_reasons[0]

    def test_judge_min_score(self, tmp_db: Storage):
        class Judge(LLMProvider):
            def name(self):
                return "judge"

            def generate(self, prompt, *, model=None):
                return json.dumps({"relevance": 1, "groundedness": 1, "instruction_following": 1})

        s = execute_run([_case(actual_response="Paris")], tmp_db, judge=Judge(), judge_min_score=3)
        assert s.results[0].status == EvalStatus.FAIL
        assert s.results[0].judge.average == 1.0


# ---------------------------------------------------------------- comparison & gate

def _two_runs(tmp_db: Storage, flakiness: float, repeats: int = 10):
    cases = [_case(id=f"c{i}", checks=[CheckType.REQUIRED_KEYWORDS], required_keywords=["Paris"])
             for i in range(4)]
    execute_run(cases, tmp_db, provider=MockProvider(), repeats=repeats, regenerate=True, run_id="base")
    execute_run(cases, tmp_db, provider=MockProvider(flakiness=flakiness, seed=5), repeats=repeats,
                regenerate=True, run_id="cand")
    return tmp_db.compare_runs("base", "cand"), tmp_db.get_run("cand")


class TestCompareAndGate:
    def test_statistical_compare(self, tmp_db: Storage):
        report, _ = _two_runs(tmp_db, flakiness=0.8)
        assert report.regressions
        assert all(r.p_value is not None for r in report.regressions)
        assert any(r.significant for r in report.regressions)
        assert report.pass_rate_delta < 0 and report.overall_p_value < 0.05
        assert report.new_flaky

    def test_gate_passes_when_identical(self, tmp_db: Storage):
        report, cand = _two_runs(tmp_db, flakiness=0.0)
        assert evaluate_gate(report, cand).passed

    def test_gate_fails_on_significant_drop(self, tmp_db: Storage):
        report, cand = _two_runs(tmp_db, flakiness=0.8)
        gate = evaluate_gate(report, cand, fail_on="significant")
        assert not gate.passed and gate.reasons

    def test_gate_thresholds(self, tmp_db: Storage):
        report, cand = _two_runs(tmp_db, flakiness=0.0)
        gate = evaluate_gate(report, cand, min_pass_rate=1.01)
        assert not gate.passed and "below the minimum" in gate.reasons[0]

    def test_single_sample_regressions_always_count(self, tmp_db: Storage):
        execute_run([_case(actual_response="Paris", checks=[CheckType.REQUIRED_KEYWORDS],
                           required_keywords=["Paris"])], tmp_db, run_id="a")
        execute_run([_case(actual_response="Lyon", checks=[CheckType.REQUIRED_KEYWORDS],
                           required_keywords=["Paris"])], tmp_db, run_id="b")
        report = tmp_db.compare_runs("a", "b")
        assert report.regressions[0].significant is None
        gate = evaluate_gate(report, tmp_db.get_run("b"), fail_on="significant")
        assert not gate.passed

    def test_storage_migrates_old_database(self, tmp_path: Path):
        import sqlite3
        db = tmp_path / "old.db"
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE TABLE runs (run_id TEXT PRIMARY KEY, prompt_version TEXT NOT NULL, model TEXT NOT NULL,
              total INTEGER NOT NULL DEFAULT 0, passed INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0,
              errors INTEGER NOT NULL DEFAULT 0, pass_rate REAL NOT NULL DEFAULT 0.0,
              avg_duration_ms REAL NOT NULL DEFAULT 0.0, timestamp TEXT NOT NULL);
            CREATE TABLE results (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
              test_case_id TEXT NOT NULL, prompt_version TEXT NOT NULL, model TEXT NOT NULL, status TEXT NOT NULL,
              checks_json TEXT NOT NULL DEFAULT '[]', failure_reasons TEXT NOT NULL DEFAULT '[]',
              duration_ms REAL NOT NULL DEFAULT 0.0, token_usage TEXT, timestamp TEXT NOT NULL);
            INSERT INTO runs VALUES ('old','v1','mock',1,1,0,0,1.0,0.1,'2025-01-01');
            INSERT INTO results (run_id,test_case_id,prompt_version,model,status,timestamp)
              VALUES ('old','t1','v1','mock','pass','2025-01-01');
        """)
        conn.commit()
        conn.close()
        s = Storage(db)
        s.connect()
        run = s.get_run("old")
        assert run.case_stats[0].test_case_id == "t1" and run.pass_rate_ci_high == 1.0
        s.close()


# ---------------------------------------------------------------- reports

class TestReports:
    def test_html_escapes_model_output(self, tmp_db: Storage):
        s = execute_run([_case(actual_response="<script>alert(1)</script>",
                               checks=[CheckType.VALID_JSON])], tmp_db, run_id="xss")
        html = render_run_html(s)
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_compare_and_markdown(self, tmp_db: Storage):
        report, cand = _two_runs(tmp_db, flakiness=0.8)
        gate = evaluate_gate(report, cand)
        assert "Quality gate failed" in render_compare_html(report, gate)
        md = render_gate_markdown(gate)
        assert md.startswith("## ❌") and "| Case |" in md


# ---------------------------------------------------------------- monitoring

class TestMonitor:
    def test_alert_fires_and_resolves(self, tmp_db: Storage):
        mon = Monitor(tmp_db, window=20, threshold=0.8, min_events=10, webhook_url="")
        for _ in range(10):
            mon.record(MonitorEvent(app="bot", input="q", response="Paris"))
        assert not mon.stats("bot").alert
        for _ in range(10):
            mon.record(MonitorEvent(app="bot", input="q", response=""))
        st = mon.stats("bot")
        assert st.alert and st.pass_rate == 0.5 and st.failure_breakdown
        for _ in range(20):
            mon.record(MonitorEvent(app="bot", input="q", response="Paris"))
        assert not mon.stats("bot").alert

    def test_no_alert_before_min_events(self, tmp_db: Storage):
        mon = Monitor(tmp_db, window=50, threshold=0.9, min_events=10, webhook_url="")
        for _ in range(5):
            mon.record(MonitorEvent(input="q", response=""))
        assert not mon.stats().alert

    def test_webhook_called_on_transition(self, tmp_db: Storage, monkeypatch):
        import app.monitor as monitor_mod
        sent: list[dict] = []
        monkeypatch.setattr(monitor_mod.httpx, "post", lambda url, json, timeout: sent.append(json))
        mon = Monitor(tmp_db, window=10, threshold=0.8, min_events=2, webhook_url="http://hook.test")
        mon.record(MonitorEvent(input="q", response=""))
        mon.record(MonitorEvent(input="q", response=""))
        mon.record(MonitorEvent(input="q", response=""))
        assert len(sent) == 1 and sent[0]["state"] == "FIRING"


# ---------------------------------------------------------------- API

@pytest.fixture()
def api_client(monkeypatch):
    from app import main
    tmpdir = tempfile.mkdtemp()
    main.storage.db_path = Path(tmpdir) / "api.db"
    main.storage._conn = None
    main.storage.connect()
    main.monitor.webhook_url = ""
    yield TestClient(main.app)
    main.storage.close()


class TestAdvancedApi:
    def test_dashboard_served(self, api_client):
        r = api_client.get("/")
        assert r.status_code == 200 and "LLM Checkpoint" in r.text

    def test_create_live_run_and_reports(self, api_client):
        r = api_client.post("/runs", json={"dataset": "live/cases.jsonl", "provider": "mock",
                                          "prompt": "v1.txt", "repeats": 2, "run_id": "api-live"})
        assert r.status_code == 200, r.text
        run = r.json()
        assert run["repeats"] == 2 and run["prompt_version"] == "v1" and run["total"] == 16
        assert api_client.get("/runs/api-live/report.html").status_code == 200
        r2 = api_client.post("/runs", json={"dataset": "live/cases.jsonl", "provider": "mock",
                                           "prompt": "v2.txt", "repeats": 2, "run_id": "api-live2"})
        assert r2.status_code == 200
        gate = api_client.get("/runs/api-live2/gate/api-live").json()
        assert gate["passed"] is True
        assert api_client.get("/runs/api-live2/compare/api-live.html").status_code == 200

    def test_path_traversal_rejected(self, api_client):
        r = api_client.post("/runs", json={"dataset": "../pyproject.toml"})
        assert r.status_code == 400
        r = api_client.post("/runs", json={"dataset": "../../etc/x.jsonl"})
        assert r.status_code == 400

    def test_list_datasets(self, api_client):
        data = api_client.get("/datasets").json()
        assert "live/cases.jsonl" in data["datasets"] and "v1.txt" in data["prompts"]

    def test_monitor_endpoints(self, api_client):
        for resp in ["Paris"] * 3 + [""] * 2:
            r = api_client.post("/monitor/events", json={"app": "web", "input": "q", "response": resp,
                                                          "latency_ms": 120})
            assert r.status_code == 200
        st = api_client.get("/monitor/stats", params={"app": "web"}).json()
        assert st["count"] == 5 and st["passed"] == 3 and st["avg_latency_ms"] == 120
        assert api_client.get("/monitor/apps").json() == ["web"]

    def test_delete_run(self, api_client):
        api_client.post("/runs", json={"dataset": "v1/cases.jsonl", "run_id": "tmp"})
        assert api_client.delete("/runs/tmp").status_code == 200
        assert api_client.get("/runs/tmp").status_code == 404
