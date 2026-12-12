"""Scene-graph schema: the contract between the NLP team and the CV/feedback team.

Required contract keys (agreed with the team lead):
    objects[]       -> id, name, attributes
    relationships[] -> subject, relation, object
    refined_prompt

Extra keys (additive, safe to ignore by a strict consumer):
    objects[].count / .color                 -> needed by the verifier 
    relationships[].type / subject_id / object_id / verifiable
    context, warnings, needs_clarification   -> ambiguity policy 
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

COLORS = {
    "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown",
    "black", "white", "gray", "grey", "golden", "silver", "violet", "cyan",
    "beige", "turquoise",
}

# Relations the CV verifier can check from 2D boxes (proposal: left/right/above/below).
VERIFIABLE_RELATIONS = {"left_of", "right_of", "above", "below"}
# Relations we extract and keep, but the MVP verifier will report as "unverified".
OTHER_RELATIONS = {"next_to", "near", "in_front_of", "behind", "on", "in"}
SUPPORTED_RELATIONS = VERIFIABLE_RELATIONS | OTHER_RELATIONS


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

    def to_dict(self) -> dict:
        return {
            "objects": [o.to_dict() for o in self.objects],
            "relationships": [r.to_dict() for r in self.relationships],
            "refined_prompt": self.refined_prompt,
            "context": list(self.context),
            "warnings": list(self.warnings),
            "needs_clarification": self.needs_clarification,
        }
