"""
Dataset loader — reads and validates JSONL test-case files.

Versioning
----------
Datasets live under ``datasets/<version>/cases.jsonl``.  To create a new
version, copy the directory (e.g. ``cp -r datasets/v1 datasets/v2``), then
edit ``datasets/v2/cases.jsonl``.  Never silently overwrite a previous
version.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import ValidationError

from app.schemas import TestCase

logger = logging.getLogger(__name__)


def load_dataset(path: str | Path) -> list[TestCase]:
    """Load and validate test cases from a JSONL file.

    Parameters
    ----------
    path : str or Path
        Path to a ``.jsonl`` file where each line is a JSON object
        matching the ``TestCase`` schema.

    Returns
    -------
    list[TestCase]
        Successfully parsed test cases.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If *any* line fails validation (fail-fast).
    """
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    cases: list[TestCase] = []
    with filepath.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Line {lineno}: invalid JSON — {exc}"
                ) from exc
            try:
                case = TestCase(**data)
            except ValidationError as exc:
                raise ValueError(
                    f"Line {lineno} (id={data.get('id', '?')}): validation error — {exc}"
                ) from exc
            cases.append(case)

    logger.info("Loaded %d test cases from %s", len(cases), filepath)
    return cases
