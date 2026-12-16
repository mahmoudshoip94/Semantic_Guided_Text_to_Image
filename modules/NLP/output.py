"""output.py - scene-graph schema, controlled prompt rendering and validation.

This file defines the OUTPUT of the NLP engine: the contract between the NLP team and the CV/feedback team.

Required contract keys (agreed with the team lead):
    objects[]       -> id, name, attributes
    relationships[] -> subject, relation, object
    refined_prompt

Extra keys (additive, safe to ignore by a strict consumer):
    objects[].count / .color                 -> needed by the verifier (proposal §05)
    relationships[].type / subject_id / object_id / verifiable
    context, warnings, needs_clarification   -> ambiguity policy (proposal §04, §05)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

COLORS = {
    "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown",
    "black", "white", "gray", "grey", "golden", "silver", "violet", "cyan",
    "beige", "turquoise", "gold",
}

# Relations the CV verifier can check from 2D boxes (proposal: left/right/above/below).
VERIFIABLE_RELATIONS = {"left_of", "right_of", "above", "below"}
# Relations we extract and keep, but the MVP verifier will report as "unverified".
OTHER_RELATIONS = {"next_to", "near", "in_front_of", "behind", "on", "in"}
SUPPORTED_RELATIONS = VERIFIABLE_RELATIONS | OTHER_RELATIONS

# Words meaning "some, but not a precise number": count stays None and a warning is raised.
VAGUE_QUANTITY = {"several", "many", "some", "few", "couple", "multiple", "numerous", "various", "lots", "bunch"}


@dataclass
class SceneObject:
    id: int
    name: str
    attributes: list[str] = field(default_factory=list)
    count: Optional[int] = 1          # None = unspecified / vague (e.g. "apples", "several")
    color: Optional[str] = None       # set only when exactly one colour attribute is present
    surface: str = ""                 # internal: noun as written (plural form); not exported

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "attributes": list(self.attributes),
            "count": self.count,
            "color": self.color,
        }


@dataclass
class Relationship:
    subject: str
    relation: str          # surface text, e.g. "sitting next to"
    object: str
    type: str              # canonical, e.g. "next_to"
    subject_id: int
    object_id: int

    @property
    def verifiable(self) -> bool:
        return self.type in VERIFIABLE_RELATIONS

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "type": self.type,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "verifiable": self.verifiable,
        }


@dataclass
class SceneGraph:
    objects: list[SceneObject] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    refined_prompt: str = ""
    context: list[str] = field(default_factory=list)    # scene/style details, never verified
    warnings: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    original_prompt: str = ""
    unverified_requirements: list[str] = field(default_factory=list)
    clarification_reasons: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)

    def flag(self, text: str, *, clarify: bool = False) -> None:
        """Keep uncertain/unsupported text outside the verified constraints."""
        if text not in self.unverified_requirements:
            self.unverified_requirements.append(text)
        if clarify:
            self.needs_clarification = True
            if text not in self.clarification_reasons:
                self.clarification_reasons.append(text)

    def to_dict(self) -> dict:
        return {
            "objects": [o.to_dict() for o in self.objects],
            "relationships": [r.to_dict() for r in self.relationships],
            "refined_prompt": self.refined_prompt,
            "context": list(self.context),
            "warnings": list(self.warnings),
            "needs_clarification": self.needs_clarification,
            "original_prompt": self.original_prompt,
            "unverified_requirements": list(self.unverified_requirements),
            "clarification_reasons": list(self.clarification_reasons),
            "validation_errors": list(self.validation_errors),
        }


# ==========================================================================
# Controlled prompt rendering: scene graph -> readable text, without adding facts
# ==========================================================================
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


# ==========================================================================
# Semantic validation: IDs, endpoints, relation types, counts, intent preservation
# ==========================================================================
def validate(data: dict, original_prompt: str | None = None) -> list[str]:
    """Return a list of error strings; empty list means the graph is valid."""
    errors: list[str] = []
    objects = data.get("objects", [])
    rels = data.get("relationships", [])
    if not isinstance(objects, list) or not all(isinstance(o, dict) for o in objects):
        return ["objects must be a list of objects"]
    if not isinstance(rels, list) or not all(isinstance(r, dict) for r in rels):
        return ["relationships must be a list of objects"]

    ids = [o.get("id") for o in objects]
    if any(type(i) is not int or i <= 0 for i in ids):
        return ["object ids must be positive integers"]
    if len(ids) != len(set(ids)):
        errors.append("duplicate object ids")
    id_set = set(ids)

    for o in objects:
        if not isinstance(o.get("name"), str) or not o["name"].strip():
            errors.append(f"object {o.get('id')} has no name")
        c = o.get("count")
        if c is not None and (type(c) is not int or c <= 0):
            errors.append(f"object {o.get('id')} ('{o.get('name')}') has non-positive count {c!r}")
        attrs = o.get("attributes", [])
        if not isinstance(attrs, list) or not all(isinstance(a, str) for a in attrs):
            errors.append(f"object {o.get('id')} attributes must be a list")
        if o.get("color") is not None and (not isinstance(o["color"], str) or o["color"] not in COLORS):
            errors.append(f"object {o.get('id')} has an unsupported color")

    if errors:
        return errors

    by_id = {o["id"]: o for o in objects}
    for r in rels:
        if type(r.get("subject_id")) is not int or type(r.get("object_id")) is not int:
            errors.append("relation endpoints must be integer object ids")
            continue
        if r.get("subject_id") not in id_set or r.get("object_id") not in id_set:
            errors.append(f"relation '{r.get('relation')}' has an unknown endpoint")
        else:
            if (r.get("subject") != by_id[r["subject_id"]]["name"]
                    or r.get("object") != by_id[r["object_id"]]["name"]):
                errors.append("relation names do not match their object ids")
        if not isinstance(r.get("relation"), str) or not r["relation"].strip():
            errors.append("relation text is missing")
        if r.get("subject_id") == r.get("object_id"):
            errors.append(f"relation '{r.get('relation')}' links an object to itself")
        if not isinstance(r.get("type"), str) or r["type"] not in SUPPORTED_RELATIONS:
            errors.append(f"unsupported relation type {r.get('type')!r}")
        elif r.get("verifiable") and r["type"] not in VERIFIABLE_RELATIONS:
            errors.append("unsupported relation marked verifiable")

    if errors:
        return errors

    # Normalize inverse directions so opposing constraints share one axis.
    directions = set()
    for r in rels:
        s, o, kind = r.get("subject_id"), r.get("object_id"), r.get("type")
        if kind in {"right_of", "below"}:
            s, o = o, s
        axis = "horizontal" if kind in {"left_of", "right_of"} else "vertical"
        if kind in VERIFIABLE_RELATIONS:
            if (o, s, axis) in directions:
                errors.append("conflicting spatial constraints")
            directions.add((s, o, axis))

    if not data.get("refined_prompt"):
        errors.append("refined_prompt is empty")

    # Intent preservation: nothing may be invented that is absent from the user's prompt.
    if original_prompt:
        low = original_prompt.lower()
        for o in objects:
            stem = o["name"].split()[-1][:4]
            if stem not in low:
                # Canonical singulars such as person/mouse must match people/mice.
                from .qwen import _normalizer, _noun_lemma
                if o["name"].split()[-1] not in {_noun_lemma(t) for t in _normalizer()(original_prompt)}:
                    errors.append(f"object '{o['name']}' does not appear in the prompt (invented?)")
            for a in o.get("attributes", []):
                if a not in low:
                    errors.append(f"attribute '{a}' of '{o['name']}' does not appear in the prompt (invented?)")
    return errors


class SceneGraphError(ValueError):
    def __init__(self, scene: dict, errors: list[str]):
        super().__init__("Revise the prompt before generation")
        self.scene = scene
        self.errors = errors


def require_generation_ready(scene: dict, prompt: str) -> None:
    """Shared gate: no generator may consume invalid or ambiguous requirements."""
    errors = validate(scene, prompt)
    errors.extend(scene.get("validation_errors", []))
    if not scene.get("objects"):
        errors.append("No concrete objects found; describe the objects explicitly")
    if scene.get("needs_clarification"):
        errors.extend(scene.get("clarification_reasons") or ["Clarify the ambiguous requirements"])
    if errors:
        raise SceneGraphError(scene, list(dict.fromkeys(errors)))
