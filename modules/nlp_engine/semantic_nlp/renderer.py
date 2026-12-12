"""Controlled prompt rendering: scene graph -> readable text, without adding facts."""
from __future__ import annotations

from .schema import SceneGraph, SceneObject

_NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
              "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
              "eighteen", "nineteen", "twenty"]


def noun_phrase(o: SceneObject) -> str:
    attrs = " ".join(o.attributes)
    if o.count == 1:
        words = f"{attrs} {o.name}".strip()
        article = "an" if words[0].lower() in "aeiou" else "a"
        return f"{article} {words}"
    noun = o.surface or o.name
    if o.count is None:
        parts = noun.split(" ", 1)
        from .extractor import VAGUE_QUANTITY
        if parts[0] in VAGUE_QUANTITY and len(parts) > 1:
            return f"{parts[0]} {attrs} {parts[1]}".replace("  ", " ")
        return f"{attrs} {noun}".strip()
    number = _NUM_WORDS[o.count] if o.count < len(_NUM_WORDS) else str(o.count)
    return f"{number} {attrs} {noun}".replace("  ", " ")


def render(graph: SceneGraph) -> str:
    by_id = {o.id: o for o in graph.objects}
    clauses: list[str] = []
    chain_end: int | None = None
    used: set[int] = set()

    for r in graph.relationships:
        subj, obj = by_id[r.subject_id], by_id[r.object_id]
        if clauses and chain_end == subj.id:
            clauses[-1] += f" {r.relation} {noun_phrase(obj)}"
        else:
            clauses.append(f"{noun_phrase(subj)} {r.relation} {noun_phrase(obj)}")
        chain_end = obj.id
        used.update((subj.id, obj.id))

    for o in graph.objects:
        if o.id not in used:
            clauses.append(noun_phrase(o))

    if not clauses and not graph.context:
        return ""
    text = " and ".join(clauses)
    if graph.context:
        text = ", ".join([text] + graph.context) if text else ", ".join(graph.context)
    return text[0].upper() + text[1:] + "."
