"""
Shared fixtures for LLM Checkpoint tests.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.storage import Storage


@pytest.fixture()
def tmp_db() -> Storage:
    """Provide a Storage backed by a temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        s = Storage(db_path=db_path)
        s.connect()
        yield s
        s.close()


@pytest.fixture()
def sample_dataset_path(tmp_path: Path) -> Path:
    """Create a minimal valid JSONL dataset file and return its path."""
    content = (
        '{"id": "t1", "input": "Hello?", "expected_behavior": "Greet", '
        '"actual_response": "Hello!", "checks": ["non_empty"]}\n'
        '{"id": "t2", "input": "Give JSON", "expected_behavior": "Return JSON", '
        '"actual_response": "{\\"a\\": 1}", "checks": ["valid_json"]}\n'
    )
    p = tmp_path / "cases.jsonl"
    p.write_text(content, encoding="utf-8")
    return p
