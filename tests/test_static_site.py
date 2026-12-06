"""Tests for the static-site export of the demo."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app import static_site
from app.static_site import (
    DASHBOARD,
    STATIC_MARKER,
    build_static_site,
    encode_component,
    static_filename,
    static_key,
)

# Requests whose keys must match between Python (exporter) and JavaScript (dashboard).
CASES = [
    ("/runs", None, "/runs"),
    ("/runs/bench-v3-ollama-llama3.2", None, "/runs/bench-v3-ollama-llama3.2"),
    ("/runs/a/gate/b", {"fail_on": "significant"}, "/runs/a/gate/b?fail_on=significant"),
    ("/benchmarks", {"dataset": "datasets/bench/cases.jsonl"}, "/benchmarks?dataset=datasets/bench/cases.jsonl"),
    ("/benchmarks.html", {"dataset": "datasets/bench/cases.jsonl"},
     "/benchmarks.html?dataset=" + "datasets%2Fbench%2Fcases.jsonl"),
    ("/monitor/stats", {"window": "100", "app": "demo-app (simulated)"},
     "/monitor/stats?window=100&app=demo-app+%28simulated%29"),
]


class TestKeys:
    def test_encode_component_matches_js_rules(self):
        assert encode_component("a b/c(d)*!'~") == "a%20b%2Fc(d)*!'~"

    def test_params_are_sorted(self):
        assert static_key("/monitor/stats", {"window": "100", "app": "demo-app (simulated)"}) \
            == "/monitor/stats?app=demo-app%20(simulated)&window=100"

    def test_filenames_are_safe_and_typed(self):
        for path, params, _ in CASES:
            name = static_filename(static_key(path, params))
            assert re.fullmatch(r"[A-Za-z0-9._~-]+", name)
            assert name.endswith(".html" if path.endswith(".html") else ".json")

    @pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
    def test_dashboard_js_produces_the_same_file_names(self):
        """Run the dashboard's own staticKey/staticFile with Node and compare."""
        html = DASHBOARD.read_text(encoding="utf-8")
        js = html[html.index("function staticKey"):html.index("const link =")]
        requests = [js_url for _, _, js_url in CASES]
        script = js + f"\nconsole.log(JSON.stringify({json.dumps(requests)}.map(u => staticFile(staticKey(u)))));"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        js_files = json.loads(out)
        py_files = ["api/" + static_filename(static_key(p, q)) for p, q, _ in CASES]
        assert js_files == py_files


class TestBuild:
    @pytest.fixture(scope="class")
    def site(self, tmp_path_factory) -> Path:
        out = tmp_path_factory.mktemp("build") / "site"
        build_static_site(out, repo_url="https://example.test/repo")
        return out

    def test_index_is_marked_static(self, site: Path):
        html = (site / "index.html").read_text(encoding="utf-8")
        assert STATIC_MARKER in html and "<script>" in html

    def test_config(self, site: Path):
        cfg = json.loads((site / "api" / static_filename("/config")).read_text())
        assert cfg["static"] is True and cfg["demo_mode"] is True
        assert cfg["repo_url"] == "https://example.test/repo"

    def test_every_dashboard_request_has_a_file(self, site: Path):
        api = site / "api"
        runs = json.loads((api / static_filename("/runs")).read_text())
        ids = [r["run_id"] for r in runs]
        assert len(ids) >= 2
        expected = [static_key("/datasets"), static_key("/benchmarks/datasets"), static_key("/monitor/apps")]
        for rid in ids:
            expected += [f"/runs/{rid}", f"/runs/{rid}/report.html"]
            for other in ids:
                if other != rid:
                    expected += [f"/runs/{rid}/regressions/{other}",
                                 static_key(f"/runs/{rid}/gate/{other}", {"fail_on": "significant"}),
                                 f"/runs/{rid}/compare/{other}.html"]
        for d in json.loads((api / static_filename("/benchmarks/datasets")).read_text()):
            expected += [static_key("/benchmarks", {"dataset": d["dataset"]}),
                         static_key("/benchmarks.html", {"dataset": d["dataset"]})]
        for app_name in json.loads((api / static_filename("/monitor/apps")).read_text()):
            expected.append(static_key("/monitor/stats", {"window": "100", "app": app_name}))
        missing = [k for k in expected if not (api / static_filename(k)).exists()]
        assert not missing

    def test_benchmark_content(self, site: Path):
        rep = json.loads((site / "api" / static_filename(
            static_key("/benchmarks", {"dataset": "datasets/bench/cases.jsonl"}))).read_text())
        assert rep["rows"][0]["model"] == "ollama/llama3.2"

    def test_build_leaves_the_api_in_normal_mode(self, site: Path):
        from app import main
        assert main.DEMO_MODE is False


def test_git_repo_url_conversion(monkeypatch):
    class Done:
        stdout = "git@github.com:someone/project.git\n"

    monkeypatch.setattr(static_site.subprocess, "run", lambda *a, **k: Done())
    assert static_site.git_repo_url() == "https://github.com/someone/project"
