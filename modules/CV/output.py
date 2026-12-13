"""output.py - verification report schema and scoring.

This file defines the OUTPUT of the CV evaluation engine: what the backend / feedback loop
and the UI receive after an image is checked against the NLP scene graph.

Every supported requirement becomes one Check with a status:
    pass     -> the image shows it
    fail     -> the image clearly contradicts it
    unknown  -> the evidence is too weak to decide (proposal §06: "allow an unknown result")

Score (proposal §07, suggested scoring rule):
    score        = passed checks / supported checks      (unknown does NOT count as a pass)
    unknown_rate = unknown checks / supported checks
    coverage     = supported requirements / all requirements (unverified ones lower it)
The CLIP similarity is reported next to the score, not inside it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

# Check kinds, in the order they appear in a report.
PRESENCE, COUNT, COLOR, RELATION = "presence", "count", "color", "relation"


@dataclass
class Detection:
    """One detected instance in the image. box = (x0, y0, x1, y1) in pixels."""
    label: str              # object name it was matched to (e.g. "dog")
    box: tuple[float, float, float, float]
    score: float
    phrase: str = ""        # raw text label returned by the detector

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "box": [round(v, 1) for v in self.box],
            "score": round(self.score, 3),
        }


@dataclass
class Check:
    kind: str               # presence | count | color | relation
    requirement: str        # human-readable, e.g. "dog count = 2"
    observed: str           # human-readable evidence, e.g. "1 confident dog"
    status: str             # pass | fail | unknown
    object_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "requirement": self.requirement,
            "observed": self.observed,
            "status": self.status,
            "object_ids": list(self.object_ids),
        }


@dataclass
class EvaluationReport:
    checks: list[Check] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)   # requirements the MVP cannot check
    clip_score: Optional[float] = None                     # prompt-image similarity, 0..100
    warnings: list[str] = field(default_factory=list)

    # ---- scoring --------------------------------------------------------
    def _count(self, status: str) -> int:
        return sum(c.status == status for c in self.checks)

    @property
    def passed(self) -> int:
        return self._count(PASS)

    @property
    def failed(self) -> int:
        return self._count(FAIL)

    @property
    def unknown(self) -> int:
        return self._count(UNKNOWN)

    @property
    def score(self) -> float:
        return self.passed / len(self.checks) if self.checks else 0.0

    @property
    def unknown_rate(self) -> float:
        return self.unknown / len(self.checks) if self.checks else 0.0

    @property
    def coverage(self) -> float:
        total = len(self.checks) + len(self.unverified)
        return len(self.checks) / total if total else 0.0

    @property
    def all_passed(self) -> bool:
        """Stop condition for the feedback loop: every supported check passed."""
        return bool(self.checks) and self.passed == len(self.checks)

    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "all_passed": self.all_passed,
            "passed": self.passed,
            "failed": self.failed,
            "unknown": self.unknown,
            "unknown_rate": round(self.unknown_rate, 3),
            "coverage": round(self.coverage, 3),
            "clip_score": None if self.clip_score is None else round(self.clip_score, 2),
            "checks": [c.to_dict() for c in self.checks],
            "unverified": list(self.unverified),
            "detections": [d.to_dict() for d in self.detections],
            "warnings": list(self.warnings),
        }


def rank_key(report: EvaluationReport) -> tuple:
    """Sort key to pick the best candidate image (proposal §07 step 04):
    more passes first, then fewer unknowns, then higher CLIP score.
    Use: best = max(reports, key=rank_key)."""
    return (report.score, -report.unknown_rate, report.clip_score or 0.0)
