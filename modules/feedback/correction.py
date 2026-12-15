"""Build a targeted correction prompt from the failed checks.

The requested scene graph is never changed and no requirement is ever removed:
we only PUT EXTRA EMPHASIS in front of the base prompt (SDXL reads about 77 tokens,
so text added at the end could be cut off).
"""
from __future__ import annotations

_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_POSITIONS = {
    "left_of": "{s} on the left side, {o} on the right side",
    "right_of": "{s} on the right side, {o} on the left side",
    "above": "{s} at the top, {o} at the bottom",
    "below": "{s} at the bottom, {o} at the top",
}


def _plural(name: str, n: int) -> str:
    if n == 1:
        return name
    irregular = {"person": "people", "man": "men", "woman": "women", "child": "children",
                 "mouse": "mice", "knife": "knives", "sheep": "sheep"}
    if name in irregular:
        return irregular[name]
    return name + ("es" if name.endswith(("s", "x", "ch", "sh")) else "s")


def _label(obj: dict) -> str:
    return f"{obj['color']} {obj['name']}" if obj.get("color") else obj["name"]


def build_correction(base_prompt: str, scene: dict, failed_checks: list) -> str:
    """failed_checks: Check objects with status 'fail' (EvaluationReport.failed_checks())."""
    objects = {o["id"]: o for o in scene.get("objects", [])}
    hints: list[str] = []
    for check in failed_checks:
        involved = [objects[i] for i in check.object_ids if i in objects]
        if not involved:
            continue
        first = involved[0]
        if check.kind == "presence":
            hints.append(f"a clearly visible {_label(first)}")
        elif check.kind == "count":
            n = sum(o.get("count") or 0 for o in involved)
            word = _NUMBERS[n] if n < len(_NUMBERS) else str(n)
            separate = "separate " if n > 1 else ""
            hints.append(f"exactly {word} {separate}{_plural(first['name'], n)}")
        elif check.kind == "color":
            hints.append(f"solid {first['color'] or check.requirement.split()[-1]} {first['name']}")
        elif check.kind == "relation" and len(check.object_ids) == 2:
            for rel in scene.get("relationships", []):
                if [rel["subject_id"], rel["object_id"]] == list(check.object_ids) and rel["type"] in _POSITIONS:
                    s, o = (objects[i] for i in check.object_ids)
                    hints.append(_POSITIONS[rel["type"]].format(s=_label(s), o=_label(o)))
                    break
    hints = list(dict.fromkeys(hints))
    return f"{', '.join(hints)}. {base_prompt}" if hints else base_prompt
