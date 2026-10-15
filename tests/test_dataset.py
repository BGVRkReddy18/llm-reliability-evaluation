"""Tests for dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.dataset import load_dataset


class TestLoadDataset:
    def test_loads_valid_file(self, sample_dataset_path: Path):
        cases = load_dataset(sample_dataset_path)
        assert len(cases) == 2
        assert cases[0].id == "t1"

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/file.jsonl")

    def test_invalid_json_line(self, tmp_path: Path):
        p = tmp_path / "bad.jsonl"
        p.write_text("not json at all\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            load_dataset(p)

    def test_validation_error(self, tmp_path: Path):
        p = tmp_path / "bad_schema.jsonl"
        # Missing required field 'expected_behavior'
        p.write_text('{"id": "t1", "input": "Q"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="validation error"):
            load_dataset(p)

    def test_empty_file(self, tmp_path: Path):
        p = tmp_path / "empty.jsonl"
        p.write_text("", encoding="utf-8")
        cases = load_dataset(p)
        assert cases == []

    def test_blank_lines_skipped(self, tmp_path: Path):
        content = (
            '\n'
            '{"id": "t1", "input": "Q", "expected_behavior": "A", "actual_response": "R", "checks": ["non_empty"]}\n'
            '\n'
        )
        p = tmp_path / "blanks.jsonl"
        p.write_text(content, encoding="utf-8")
        cases = load_dataset(p)
        assert len(cases) == 1
