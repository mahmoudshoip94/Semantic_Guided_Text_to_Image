"""Repeat only original graph facts; retain the entire original user text."""
from __future__ import annotations
from dataclasses import dataclass, field
from modules.CV.output import FAIL

_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
_RELATIONS = {"left_of": "to the left of", "right_of": "to the right of", "above": "above", "below": "below"}


@dataclass
class CorrectionPlan:
    prompt: str
    applied: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    token_counts: list[dict] = field(default_factory=list)
    reason: str = ""
    audit: dict = field(default_factory=lambda: {"requested_method": "rule_based", "method": "rule_based",
                                               "executed_method": "rule_based", "transformer_invoked": False,
                                               "strategy": "Repeat confirmed failed facts while retaining original text",
                                               "model": None, "device": None, "seconds": None, "fallback_reason": None})


def _plural(name, n):
    if n == 1:
        return name
    irregular = {"person": "people", "man": "men", "woman": "women", "child": "children",
                 "mouse": "mice", "knife": "knives", "sheep": "sheep"}
    if name in irregular:
        return irregular[name]
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + ("es" if name.endswith(("s", "x", "ch", "sh")) else "s")


def _label(obj, count=False):
    n = obj.get("count")
    attrs = list(dict.fromkeys(obj.get("attributes", [])))
    if obj.get("color") and obj["color"] not in attrs:
        attrs.append(obj["color"])
    name = _plural(obj["name"], n)
    text = " ".join(attrs + [name])
    if count and n is not None:
        number = _NUMBERS[n] if n < len(_NUMBERS) else str(n)
        text = f"{number} {text}"
    return text


def _object_facts(objects):
    # Identical groups are summed rather than repeated as conflicting singulars.
    groups = {}
    for obj in objects:
        key = (obj["name"], tuple(obj.get("attributes", [])), obj.get("color"))
        groups.setdefault(key, []).append(obj)
    facts = []
    for group in groups.values():
        merged = dict(group[0])
        counts = [o.get("count") for o in group]
        merged["count"] = sum(counts) if all(type(n) is int for n in counts) else None
        facts.append(_label(merged, count=True))
    return "; ".join(facts)


def plan_correction(original_prompt, scene, failed_checks, validate_prompt=None):
    plan = CorrectionPlan(original_prompt)
    if validate_prompt is None:
        plan.reason = "Correction skipped: native FLUX.2 Klein token validation is unavailable"
        return plan
    plan.token_counts = validate_prompt(original_prompt)
    objects = {o["id"]: o for o in scene.get("objects", [])}
    hints = []
    for check in failed_checks:
        if check.status != FAIL:
            continue  # UNKNOWN is never a correction target.
        if not check.object_ids or any(i not in objects for i in check.object_ids):
            plan.skipped.append(f"Cannot safely identify: {check.requirement}")
            continue
        involved = [objects[i] for i in check.object_ids]
        hint = None
        if check.kind in {"presence", "count"}:
            if check.kind != "count" or all(type(o.get("count")) is int for o in involved):
                hint = _object_facts(involved)
        elif check.kind == "color" and len(involved) == 1 and involved[0].get("color"):
            hint = _label(involved[0])
        elif check.kind == "relation":
            matches = [r for r in scene.get("relationships", [])
                       if [r["subject_id"], r["object_id"]] == check.object_ids
                       and r["type"] in _RELATIONS
                       and f"{r['subject']} {r['relation']} {r['object']}" == check.requirement]
            if len(matches) == 1:
                r = matches[0]
                hint = f"{_label(objects[r['subject_id']])} {_RELATIONS[r['type']]} {_label(objects[r['object_id']])}"
        if not hint:
            plan.skipped.append(f"No intent-preserving correction available: {check.requirement}")
            continue
        hint = " ".join(str(hint).split())
        normalized_hint = " ".join(str(hint).lower().replace(" ", " ").split())
        if normalized_hint in {" ".join(h.lower().split()) for h in hints}:
            continue
        candidate = original_prompt + (" " if original_prompt.rstrip().endswith((".", "!", "?")) else ". ") + "; ".join(hints + [hint]) + "."
        try:
            counts = validate_prompt(candidate)
        except ValueError as exc:
            # Skip extra emphasis, never shorten or truncate original requirements.
            plan.skipped.append(f"{check.requirement}: {exc}")
            continue
        hints.append(hint)
        plan.prompt, plan.token_counts = candidate, counts
        plan.applied.append({"kind": check.kind, "object_ids": list(check.object_ids),
                             "requirement": check.requirement, "text": hint})
    plan.reason = ("Repeated confirmed failed facts; all original text retained" if plan.applied
                   else "No safe correction fits; best candidate retained")
    return plan


def build_correction(base_prompt, scene, failed_checks, validate_prompt=None):
    """Compatibility entry point; callers needing an audit use plan_correction."""
    return plan_correction(base_prompt, scene, failed_checks, validate_prompt).prompt
