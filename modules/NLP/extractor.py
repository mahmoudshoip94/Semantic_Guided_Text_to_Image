"""extractor.py - rule-based + spaCy extraction: entities, attributes, counts, relations.

CPU only. No LLM. Uses en_core_web_sm for POS tagging and dependency parsing,
and deterministic rules for normalisation (proposal §04: "team-owned logic").
"""
from __future__ import annotations

from .output import COLORS, VAGUE_QUANTITY, Relationship, SceneGraph, SceneObject

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "single": 1, "zero": 0,
}
NEGATIONS = {"no", "not", "without", "never", "n't", "none"}

# Nouns that describe the picture / location in the picture, not a physical object to detect.
POSITION_NOUNS = {
    "front", "side", "top", "left", "right", "middle", "background", "foreground", "center",
    "centre", "edge", "corner", "back", "bottom",
}
SCENE_NOUNS = {
    "photograph", "photo", "photography", "picture", "image", "render", "shot", "scene", "view",
    "sunset", "sunrise", "night", "day", "morning", "evening", "afternoon", "dusk", "dawn",
    "lighting",
}
STOP_NOUNS = POSITION_NOUNS | SCENE_NOUNS

# (words, canonical type) - longest first so "on top of" wins over "on".
RELATION_PHRASES: list[tuple[tuple[str, ...], str]] = sorted(
    [
        (("to", "the", "left", "of"), "left_of"),
        (("on", "the", "left", "side", "of"), "left_of"),
        (("on", "the", "left", "of"), "left_of"),
        (("at", "the", "left", "of"), "left_of"),
        (("left", "of"), "left_of"),
        (("to", "the", "right", "of"), "right_of"),
        (("on", "the", "right", "side", "of"), "right_of"),
        (("on", "the", "right", "of"), "right_of"),
        (("at", "the", "right", "of"), "right_of"),
        (("right", "of"), "right_of"),
        (("on", "top", "of"), "on"),
        (("above",), "above"),
        (("over",), "above"),
        (("below",), "below"),
        (("under",), "below"),
        (("underneath",), "below"),
        (("beneath",), "below"),
        (("next", "to"), "next_to"),
        (("beside",), "next_to"),
        (("near",), "near"),
        (("close", "to"), "near"),
        (("in", "front", "of"), "in_front_of"),
        (("behind",), "behind"),
        (("inside",), "in"),
        (("on",), "on"),
        (("in",), "in"),
    ],
    key=lambda p: -len(p[0]),
)


def _to_int(tok) -> int | None:
    text = tok.lower_
    if text.isdigit():
        return int(text)
    return NUMBER_WORDS.get(text)


class SceneExtractor:
    def __init__(self, nlp):
        self.nlp = nlp

    # ------------------------------------------------------------------ public
    def extract(self, prompt: str) -> SceneGraph:
        doc = self.nlp(prompt.strip())
        graph = SceneGraph()

        self._check_negation(doc, graph)
        heads = self._object_heads(doc, graph)
        removed: set[int] = set()

        for tok in heads:
            obj = self._build_object(tok, len(graph.objects) + 1, graph, removed)
            if obj is not None:
                graph.objects.append(obj)
                self._head_to_obj[tok.i] = obj

        self._extract_relations(doc, graph)
        if not graph.objects:
            graph.warnings.append("no concrete objects found in the prompt")
            graph.needs_clarification = True
        return graph

    # --------------------------------------------------------------- internals
    def _check_negation(self, doc, graph: SceneGraph) -> None:
        for tok in doc:
            if tok.lower_ in NEGATIONS or tok.dep_ == "neg":
                graph.warnings.append(
                    f"negation '{tok.text}' detected; negation is not supported and was not enforced"
                )
                return

    def _object_heads(self, doc, graph: SceneGraph) -> list:
        self._head_to_obj: dict[int, SceneObject] = {}
        heads = []
        for tok in doc:
            if tok.pos_ not in ("NOUN", "PROPN"):
                continue
            # compound modifiers belong to their head noun ("traffic light")
            if tok.dep_ == "compound" and tok.head.pos_ in ("NOUN", "PROPN") and tok.lower_ not in COLORS:
                continue
            if tok.lower_ in POSITION_NOUNS:
                continue                      # part of a relation phrase ("to the left of")
            if tok.lower_ in SCENE_NOUNS:
                self._add_context(tok, graph)
                continue
            heads.append(tok)
        return heads

    def _add_context(self, tok, graph: SceneGraph) -> None:
        words = [c.lower_ for c in tok.lefts if c.dep_ in ("amod", "compound")] + [tok.lower_]
        text = " ".join(words)
        if tok.dep_ == "pobj" and tok.head.pos_ == "ADP":
            text = f"{tok.head.lower_} {text}"
        if text not in graph.context:
            graph.context.append(text)

    def _build_object(self, tok, new_id: int, graph: SceneGraph, removed: set[int]) -> SceneObject | None:
        # "no dog" -> not an object we may require; flag it instead
        if any(c.dep_ == "det" and c.lower_ == "no" for c in tok.children):
            return None

        compounds = [c.lower_ for c in tok.lefts if c.dep_ == "compound" and c.lower_ not in COLORS
                     and c.pos_ in ("NOUN", "PROPN")]
        name = " ".join(compounds + [tok.lemma_.lower()])
        surface = " ".join(compounds + [tok.lower_])

        attributes: list[str] = []
        vague = False

        def add_attr(t):
            w = t.lower_
            if w in VAGUE_QUANTITY:
                return True
            if _to_int(t) is not None and t.dep_ in ("nummod", "det", "quantmod"):
                return False
            if w not in attributes:
                attributes.append(w)
            return False

        for c in tok.children:
            if c.dep_ == "amod" or (c.dep_ == "compound" and c.lower_ in COLORS):
                if c.lower_ in NUMBER_WORDS or c.like_num:
                    continue
                vague |= add_attr(c)
                for conj in c.conjuncts:
                    if conj.i != c.i and conj.pos_ == "ADJ":
                        vague |= add_attr(conj)
        # predicative adjective: "the car is red"
        if tok.dep_ == "nsubj" and tok.head.lemma_ == "be":
            for c in tok.head.children:
                if c.dep_ == "acomp":
                    vague |= add_attr(c)
                    for conj in c.conjuncts:
                        if conj.i != c.i and conj.pos_ == "ADJ":
                            vague |= add_attr(conj)

        colors = [a for a in attributes if a in COLORS]
        color = colors[0] if len(colors) == 1 else None
        if len(colors) > 1:
            graph.warnings.append(f"'{name}' has several colours {colors}; colour left unconstrained")

        count = self._count(tok, name, vague, graph)
        if count is None:
            q = [c.lower_ for c in tok.lefts if c.lower_ in VAGUE_QUANTITY]
            surface = " ".join(q + [surface])
        return SceneObject(id=new_id, name=name, attributes=attributes, count=count,
                           color=color, surface=surface)

    def _count(self, tok, name: str, vague: bool, graph: SceneGraph) -> int | None:
        for c in tok.children:
            if c.dep_ in ("nummod", "det", "amod", "quantmod") and _to_int(c) is not None:
                return _to_int(c)
        if vague or any(c.lower_ in VAGUE_QUANTITY for c in tok.children):
            graph.warnings.append(f"vague quantity for '{name}'; exact count not enforced")
            return None
        if tok.tag_ in ("NNS", "NNPS"):
            graph.warnings.append(f"plural '{tok.text}' without an explicit number; count not enforced")
            return None
        return 1

    # --------------------------------------------------------------- relations
    def _extract_relations(self, doc, graph: SceneGraph) -> None:
        n = len(doc)
        i = 0
        while i < n:
            match = self._match_phrase(doc, i)
            if match is None:
                i += 1
                continue
            length, rtype = match
            j = i + length
            first = doc[i]
            if length == 1 and first.pos_ not in ("ADP", "ADV"):
                i += 1
                continue

            subj = self._nearest(doc, before=i)
            obj = self._nearest(doc, after=j)
            if subj is None or obj is None or subj.id == obj.id:
                graph.warnings.append(
                    f"relation '{doc[i:j].text}' could not be attached to two objects; ignored"
                )
                i = j
                continue

            # include a directly preceding participle: "sitting next to"
            start = i
            if i > 0 and doc[i - 1].pos_ == "VERB" and doc[i - 1].tag_ in ("VBG", "VBN"):
                start = i - 1
            text = doc[start:j].text.lower()

            graph.relationships.append(Relationship(
                subject=subj.name, relation=text, object=obj.name, type=rtype,
                subject_id=subj.id, object_id=obj.id,
            ))
            self._flag_attachment_ambiguity(doc, subj, text, graph)
            i = j

    @staticmethod
    def _match_phrase(doc, i):
        for words, rtype in RELATION_PHRASES:
            span = doc[i:i + len(words)]
            if len(span) == len(words) and tuple(t.lower_ for t in span) == words:
                return len(words), rtype
        return None

    def _nearest(self, doc, before: int | None = None, after: int | None = None):
        if before is not None:
            cands = [(i, o) for i, o in self._head_to_obj.items() if i < before]
            return max(cands)[1] if cands else None
        cands = [(i, o) for i, o in self._head_to_obj.items() if i >= after]
        return min(cands)[1] if cands else None

    def _flag_attachment_ambiguity(self, doc, subj: SceneObject, rel_text: str, graph: SceneGraph) -> None:
        for i, o in self._head_to_obj.items():
            if o.id == subj.id:
                siblings = [c for c in doc[i].conjuncts if c.i != i and c.i in self._head_to_obj]
                if siblings:
                    names = ", ".join(self._head_to_obj[c.i].name for c in siblings)
                    graph.warnings.append(
                        f"ambiguous attachment: '{rel_text}' was applied to '{subj.name}' only; "
                        f"it may also apply to: {names}"
                    )
