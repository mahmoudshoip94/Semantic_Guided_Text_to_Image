"""Semantic validation  IDs, endpoints, relation types, counts, intent preservation."""
from __future__ import annotations

from .schema import SUPPORTED_RELATIONS


def validate(data: dict, original_prompt: str | None = None) -> list[str]:
    """Return a list of error strings; empty list means the graph is valid."""
    errors: list[str] = []
    objects = data.get("objects", [])
    rels = data.get("relationships", [])

    ids = [o.get("id") for o in objects]
    if len(ids) != len(set(ids)):
        errors.append("duplicate object ids")
    id_set = set(ids)

    for o in objects:
        if not o.get("name"):
            errors.append(f"object {o.get('id')} has no name")
        c = o.get("count")
        if c is not None and (not isinstance(c, int) or c <= 0):
            errors.append(f"object {o.get('id')} ('{o.get('name')}') has non-positive count {c!r}")
        if not isinstance(o.get("attributes", []), list):
            errors.append(f"object {o.get('id')} attributes must be a list")

    for r in rels:
        if r.get("subject_id") not in id_set or r.get("object_id") not in id_set:
            errors.append(f"relation '{r.get('relation')}' has an unknown endpoint")
        if r.get("subject_id") == r.get("object_id"):
            errors.append(f"relation '{r.get('relation')}' links an object to itself")
        if r.get("type") not in SUPPORTED_RELATIONS:
            errors.append(f"unsupported relation type {r.get('type')!r}")

    if not data.get("refined_prompt"):
        errors.append("refined_prompt is empty")

    # Intent preservation: nothing may be invented that is absent from the user's prompt.
    if original_prompt:
        low = original_prompt.lower()
        for o in objects:
            stem = o["name"].split()[-1][:4]
            if stem not in low:
                errors.append(f"object '{o['name']}' does not appear in the prompt (invented?)")
            for a in o.get("attributes", []):
                if a not in low:
                    errors.append(f"attribute '{a}' of '{o['name']}' does not appear in the prompt (invented?)")
    return errors
