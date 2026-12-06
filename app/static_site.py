"""
Export the read-only demo as a static website: plain files, no server.

The exporter starts the API in demo mode in-process, requests every page and
JSON response the dashboard can ask for (including every run-vs-run
comparison), and writes them into a folder next to a copy of the dashboard.
The dashboard detects the static build and reads those files instead of
calling the API, so the site can be served by any static host: a free
Hugging Face static Space, GitHub Pages, or ``python -m http.server``.

    python -m app.static_site --out site

File names are derived from the request path and query by ``static_key``;
``staticKey`` in the dashboard implements the same mapping.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = Path(__file__).resolve().parent / "static" / "dashboard.html"
STATIC_MARKER = '<meta name="llmc-static" content="1">'
DEFAULT_MONITOR_WINDOW = 100

# Characters encodeURIComponent leaves alone, beyond letters, digits and "-_.~".
_URI_COMPONENT_SAFE = "!'()*"
_FILE_SAFE = re.compile(r"[A-Za-z0-9._-]")


def encode_component(value: str) -> str:
    """Python equivalent of JavaScript's encodeURIComponent."""
    return quote(value, safe=_URI_COMPONENT_SAFE)


def static_key(path: str, params: dict[str, str] | None = None) -> str:
    """Request path + query, with parameters sorted, as the dashboard builds it."""
    if not params:
        return path
    query = "&".join(f"{k}={encode_component(str(v))}" for k, v in sorted(params.items()))
    return f"{path}?{query}"


def static_filename(key: str) -> str:
    """A file name that is safe on every static host for a request key.

    The extension follows the path (before any query): HTML pages stay
    ``.html`` so browsers render them, everything else becomes ``.json``.
    """
    name = "".join(c if _FILE_SAFE.match(c) else f"~{ord(c):x}" for c in key)
    ext = ".html" if key.split("?", 1)[0].endswith(".html") else ".json"
    return name if name.endswith(ext) else name + ext


def git_repo_url() -> str | None:
    """The origin remote as a browsable https URL, if this is a git checkout."""
    try:
        url = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if url.startswith("git@") and ":" in url:
        host, path = url[4:].split(":", 1)
        url = f"https://{host}/{path}"
    url = re.sub(r"\.git$", "", url)
    return url if url.startswith("https://") else None


class _Exporter:
    def __init__(self, client: TestClient, out: Path) -> None:
        self.client = client
        self.api_dir = out / "api"
        self.api_dir.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def save(self, path: str, params: dict[str, str] | None = None):
        resp = self.client.get(path, params=params)
        if resp.status_code != 200:
            raise RuntimeError(f"GET {path} {params or ''} returned {resp.status_code}: {resp.text[:200]}")
        target = self.api_dir / static_filename(static_key(path, params))
        target.write_bytes(resp.content)
        self.count += 1
        return resp.json() if resp.headers.get("content-type", "").startswith("application/json") else None


def build_static_site(out: Path, *, seed: Path | None = None, repo_url: str | None = None) -> int:
    """Write the static demo into *out* (replaced if it exists). Returns the number of API files."""
    from app import demo, main  # imported here so the API reads demo settings at build time

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    original = (main.DEMO_MODE, main.storage.db_path, main.storage._conn)
    tmp = Path(tempfile.mkdtemp()) / "static-build.db"
    main.DEMO_MODE = True
    main.storage.db_path, main.storage._conn = tmp, None
    if seed is not None:
        original_seed, demo.SEED_PATH = demo.SEED_PATH, seed
    try:
        with TestClient(main.app) as client:
            ex = _Exporter(client, out)
            cfg = client.get("/config").json() | {"static": True}
            cfg["repo_url"] = repo_url or cfg.get("repo_url") or git_repo_url()
            (ex.api_dir / static_filename("/config")).write_text(json.dumps(cfg), encoding="utf-8")
            ex.count += 1
            ex.save("/datasets")

            runs = ex.save("/runs")
            ids = [r["run_id"] for r in runs]
            for rid in ids:
                ex.save(f"/runs/{encode_component(rid)}")
                ex.save(f"/runs/{encode_component(rid)}/report.html")
            for cur, base in itertools.permutations(ids, 2):
                c, b = encode_component(cur), encode_component(base)
                ex.save(f"/runs/{c}/regressions/{b}")
                ex.save(f"/runs/{c}/gate/{b}", {"fail_on": "significant"})
                ex.save(f"/runs/{c}/compare/{b}.html")

            for d in ex.save("/benchmarks/datasets"):
                ex.save("/benchmarks", {"dataset": d["dataset"]})
                ex.save("/benchmarks.html", {"dataset": d["dataset"]})

            window = str(DEFAULT_MONITOR_WINDOW)
            ex.save("/monitor/stats", {"window": window})
            for app_name in ex.save("/monitor/apps"):
                ex.save("/monitor/stats", {"window": window, "app": app_name})
            count = ex.count
    finally:
        main.DEMO_MODE = original[0]
        main.storage.db_path, main.storage._conn = original[1], original[2]
        if seed is not None:
            demo.SEED_PATH = original_seed

    html = DASHBOARD.read_text(encoding="utf-8")
    html = html.replace("<meta charset=\"utf-8\">", "<meta charset=\"utf-8\">\n" + STATIC_MARKER, 1)
    (out / "index.html").write_text(html, encoding="utf-8")
    return count


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the read-only demo as a static website.")
    parser.add_argument("--out", default="site", help="Output folder (replaced if it exists)")
    parser.add_argument("--repo-url", default=None, help="Source link for the demo banner "
                        "(default: the git origin remote)")
    args = parser.parse_args(argv)
    for noisy in ("httpx", "httpx2", "app"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    n = build_static_site(Path(args.out), repo_url=args.repo_url)
    print(f"Static site written to {args.out}/ ({n} API files + index.html)")
    print(f"Preview it with: python -m http.server -d {args.out} 8080")


if __name__ == "__main__":
    main_cli()
