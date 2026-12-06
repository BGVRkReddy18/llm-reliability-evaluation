"""
Versioned prompt templates.

Templates live in ``prompts/<version>.txt`` and use two placeholders:
``{input}`` (the test-case question) and ``{context}`` (its grounding
context, or "(none)").  The file name is the prompt version, so changing a
prompt means adding ``prompts/v3.txt`` and comparing the runs, never
editing an old version in place.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.schemas import TestCase


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    text: str
    path: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> "PromptTemplate":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Prompt template not found: {p}")
        text = p.read_text(encoding="utf-8")
        if "{input}" not in text:
            raise ValueError(f"Prompt template {p} must contain an {{input}} placeholder.")
        return cls(version=p.stem, text=text, path=str(p))

    @property
    def fingerprint(self) -> str:
        """Short hash of the template text, stored with each run."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:10]

    def render(self, case: TestCase) -> str:
        # Plain replacement (not str.format) so templates may contain JSON braces.
        return self.text.replace("{context}", case.context or "(none)").replace(
            "{input}", case.input
        )
