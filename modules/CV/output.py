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
import math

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
    id: str = ""
    uncertain: bool = False
    notes: list[str] = field(default_factory=list)
    suppressed_by: Optional[str] = None

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "box": [round(v, 1) for v in self.box],
            "score": round(self.score, 3),
            "semantic_adherence_score": round(self.score, 3),
            "phrase": self.phrase,
            "uncertain": self.uncertain,
            "notes": list(self.notes),
            "suppressed_by": self.suppressed_by,
        }


@dataclass
class Check:
    kind: str               # presence | count | color | relation
    requirement: str        # human-readable, e.g. "dog count = 2"
    observed: str           # human-readable evidence, e.g. "1 confident dog"
    status: str             # pass | fail | unknown
    object_ids: list[int] = field(default_factory=list)
    detection_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "requirement": self.requirement,
            "observed": self.observed,
            "status": self.status,
            "object_ids": list(self.object_ids),
            "detection_ids": list(self.detection_ids),
        }


@dataclass
class EvaluationReport:
    checks: list[Check] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)   # requirements the MVP cannot check
    clip_score: Optional[float] = None                     # prompt-image similarity, 0..100
    warnings: list[str] = field(default_factory=list)
    raw_detections: list[Detection] = field(default_factory=list)
    assignments: list[dict] = field(default_factory=list)
    color_evidence: list[dict] = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)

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
            "clip_score": (round(self.clip_score, 2) if self.clip_score is not None
                           and math.isfinite(self.clip_score) else None),
            "checks": [c.to_dict() for c in self.checks],
            "unverified": list(self.unverified),
            "detections": [d.to_dict() for d in self.detections],
            "warnings": list(self.warnings),
            "raw_detections": [d.to_dict() for d in self.raw_detections],
            "assignments": list(self.assignments),
            "color_evidence": list(self.color_evidence),
            "thresholds": dict(self.thresholds),
        }


def rank_key(report: EvaluationReport) -> tuple:
    """Sort key to pick the best candidate image (proposal §07 step 04):
    More supported passes first, then fewer confirmed failures, then CLIP
    prompt-image similarity. CLIP is not a visual quality measurement.
    Use: best = max(reports, key=rank_key)."""
    clip = report.clip_score
    return (report.score, -report.failed,
            clip if clip is not None and math.isfinite(clip) else float("-inf"))
