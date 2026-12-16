"""relations.py - 2D spatial relation checks from boxes (proposal §06 B).

Supported (same list as the NLP contract's VERIFIABLE_RELATIONS):
    left_of, right_of, above, below
Image coordinates: x grows to the right, y grows DOWN, so "above" = smaller y.

Each (subject instance, object instance) pair is compared by box centres with a margin
of MARGIN x image size. Inside the margin the pair is unknown (too close to call).
Aggregation over instances (e.g. "two apples left of a bottle"):
    every pair passes -> pass,  any pair clearly wrong -> fail,  otherwise unknown.
"""
from __future__ import annotations

from .output import FAIL, PASS, UNKNOWN, Detection

VERIFIABLE = {"left_of", "right_of", "above", "below"}
MARGIN = 0.03           # 3% of the image width / height


def pair_status(relation: str, subj: Detection, obj: Detection, size: tuple[int, int]) -> str:
    if subj is obj or (subj.id and subj.id == obj.id) or subj.uncertain or obj.uncertain:
        return UNKNOWN
    (sx, sy), (ox, oy) = subj.center, obj.center
    width, height = size
    if relation in ("left_of", "right_of"):
        diff, margin = ox - sx, MARGIN * width          # > 0 when subject is left of object
        if relation == "right_of":
            diff = -diff
    elif relation in ("above", "below"):
        diff, margin = oy - sy, MARGIN * height         # > 0 when subject is above object
        if relation == "below":
            diff = -diff
    else:
        return UNKNOWN
    if diff > margin:
        return PASS
    if diff < -margin:
        return FAIL
    return UNKNOWN


def check_relation(
    relation: str,
    subjects: list[Detection],
    objects: list[Detection],
    size: tuple[int, int],
) -> tuple[str, str]:
    """Return (status, observed text)."""
    if relation not in VERIFIABLE:
        return UNKNOWN, f"'{relation}' cannot be checked from 2D boxes"
    if not subjects or not objects:
        missing = "subject" if not subjects else "object"
        return UNKNOWN, f"{missing} not detected"

    statuses = [pair_status(relation, s, o, size) for s in subjects for o in objects]
    n_pass, n_fail = statuses.count(PASS), statuses.count(FAIL)
    observed = f"{n_pass}/{len(statuses)} instance pairs agree"
    if n_fail:
        return FAIL, observed + f", {n_fail} contradict"
    if n_pass == len(statuses):
        return PASS, observed
    return UNKNOWN, observed + " (rest too close to call)"
