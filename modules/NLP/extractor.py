"""extractor.py - rule-based + spaCy extraction: entities, attributes, counts, relations.

CPU only. No LLM. Uses en_core_web_sm for POS tagging and dependency parsing,
and deterministic rules for normalisation (proposal §04: "team-owned logic").
"""
from __future__ import annotations

from .output import COLORS, VAGUE_QUANTITY, VERIFIABLE_RELATIONS, Relationship, SceneGraph, SceneObject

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
    "lighting", "shadow", "shadows", "texture", "detail", "details", "style", "background",
}
STYLE_ADJECTIVES = {
    "realistic", "photorealistic", "cinematic", "detailed", "dramatic", "soft", "sharp",
    "painterly", "vivid", "minimal", "surreal", "natural",
}
COLLECTIVE_REFERENCES = {
    "object", "objects", "thing", "things", "item", "items", "everything", "all",
}
STOP_NOUNS = POSITION_NOUNS | SCENE_NOUNS | COLLECTIVE_REFERENCES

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


def spatial_scaffold_tokens(doc) -> set[int]:
    """Recognize neutral 'is positioned/located ... left of ...' grammar only.

    A linking predicate needs a copular/passive 'be' and an attached explicit
    supported relation. Arbitrary actions, agents and ungrounded adjectives stay
    semantic content; modifiers are never removed.
    """
    links = set()
    for token in doc:
        if token.lower_ not in {"positioned", "located", "placed", "situated"} or token.pos_ not in {"VERB", "ADJ"}:
            continue
        complement = token.head.lemma_ == "be" and token.dep_ in {"acomp", "attr", "oprd"}
        passive = any(c.lemma_ == "be" and c.dep_ in {"aux", "auxpass", "cop"} for c in token.children)
        if not (complement or passive) or any(c.dep_ == "agent" or c.lower_ == "by" for c in token.children):
            continue
        for i in range(token.sent.start, token.sent.end):
            for words, kind in RELATION_PHRASES:
                if kind not in VERIFIABLE_RELATIONS:
                    continue
                span = doc[i:i + len(words)]
                if len(span) != len(words) or tuple(t.lower_ for t in span) != words:
                    continue
                if span.root.head.i == token.i or (complement and span.root.head.i == token.head.i):
                    links.add(token.i)
    return links


class SceneExtractor:
    def __init__(self, nlp):
        self.nlp = nlp

    # ------------------------------------------------------------------ public
    def extract(self, prompt: str) -> SceneGraph:
        doc = self.nlp(prompt.strip())
        graph = SceneGraph(original_prompt=prompt)
        self._spatial_scaffolds = spatial_scaffold_tokens(doc)

        self._check_negation(doc, graph)
        for sent in doc.sents:
            low = sent.text.lower()
            if any(p in low for p in ("at least", "at most", "more than", "less than", "fewer than",
                                       "between ", "approximately", "about ", "around ")):
                graph.flag(f"Non-exact quantity or ambiguous qualifier: {sent.text}", clarify=True)
        for tok in doc:
            if tok.pos_ == "PRON" and tok.lower_ not in {"there"}:
                graph.flag(f"Unresolved reference '{tok.text}'; repeat the object name", clarify=True)
            if tok.lower_ in {"or", "either", "neither"}:
                graph.flag(f"Alternative requirements in: {tok.sent.text}", clarify=True)
            if tok.pos_ == "VERB" and tok.lemma_ != "be" and tok.i not in self._spatial_scaffolds:
                graph.flag(f"Action not verified: {tok.text} ({tok.sent.text})")
            if tok.dep_ == "advmod" and tok.lower_ not in POSITION_NOUNS:
                graph.flag(f"Modifier not verified: {tok.text} ({tok.sent.text})")
        heads = self._object_heads(doc, graph)

        for tok in heads:
            obj = self._build_object(tok, len(graph.objects) + 1, graph)
            if obj is None:
                continue
            definite = any(c.dep_ == "det" and c.lower_ in {"the", "this", "that", "these", "those"}
                           for c in tok.children)
            repeated = next((existing for existing in graph.objects
                             if existing.name == obj.name
                             and (existing.color is None or obj.color is None or existing.color == obj.color)), None)
            if definite and repeated is not None:
                if repeated.count is None or obj.count is None:
                    repeated.count = None
                elif obj.count != repeated.count:
                    repeated.count = max(repeated.count, obj.count)
                repeated.attributes = list(dict.fromkeys(repeated.attributes + obj.attributes))
                repeated.surface = repeated.surface or obj.surface
                self._head_to_obj[tok.i] = repeated
                continue
            obj.id = len(graph.objects) + 1
            graph.objects.append(obj)
            self._head_to_obj[tok.i] = obj

        self._extract_relations(doc, graph)
        if not graph.objects:
            graph.warnings.append("no concrete objects found in the prompt")
            graph.needs_clarification = True
        return graph

    # --------------------------------------------------------------- internals
    def _check_negation(self, doc, graph: SceneGraph) -> None:
        # Scope is deliberately conservative: do not turn any part of a negated
        # sentence into a positive requirement. Ask for a supported restatement.
        self._excluded: set[int] = set()
        for tok in doc:
            if tok.lower_ in NEGATIONS or tok.dep_ == "neg":
                self._excluded.update(t.i for t in tok.sent)
                graph.flag(f"Negation is unsupported: {tok.sent.text}", clarify=True)

    def _object_heads(self, doc, graph: SceneGraph) -> list:
        self._head_to_obj: dict[int, SceneObject] = {}
        heads = []
        for tok in doc:
            if tok.i in self._excluded:
                continue
            if tok.pos_ not in ("NOUN", "PROPN"):
                continue
            # compound modifiers belong to their head noun ("traffic light")
            if tok.dep_ == "compound" and tok.head.pos_ in ("NOUN", "PROPN") and tok.lower_ not in COLORS:
                continue
            if tok.lower_ in POSITION_NOUNS:
                continue                      # part of a relation phrase ("to the left of")
            if tok.lower_ in SCENE_NOUNS or tok.lower_ in COLLECTIVE_REFERENCES:
                if tok.lower_ in COLLECTIVE_REFERENCES:
                    phrase = "all objects" if tok.sent.text.lower().find("all objects") >= 0 else tok.lower_
                    if phrase not in graph.context:
                        graph.context.append(phrase)
                else:
                    self._add_context(tok, graph)
                continue
            if (tok.lemma_.lower() in {"table", "desk", "shelf", "floor", "ground"}
                    and tok.dep_ == "pobj" and tok.head.lower_ == "on"):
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
            graph.flag(f"Context not verified: {text}")

    def _build_object(self, tok, new_id: int, graph: SceneGraph) -> SceneObject | None:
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
            if t.i in self._spatial_scaffolds:
                return False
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
        if color == "beige":
            color = None  # Outside the CV color vocabulary; retain only as unverified.
        if len(colors) > 1:
            graph.warnings.append(f"'{name}' has several colours {colors}; colour left unconstrained")
            graph.flag(f"Multiple colors for '{name}': {', '.join(colors)}", clarify=True)

        for attr in attributes:
            if attr not in COLORS or attr == "beige":
                graph.flag(f"{name}: {attr} (unsupported attribute)")

        count = self._count(tok, name, vague, graph)
        if count is None:
            q = [c.lower_ for c in tok.lefts if c.lower_ in VAGUE_QUANTITY]
            surface = " ".join(q + [surface])
        return SceneObject(id=new_id, name=name, attributes=attributes, count=count,
                           color=color, surface=surface)

    def _count(self, tok, name: str, vague: bool, graph: SceneGraph) -> int | None:
        for c in tok.children:
            if c.dep_ == "nummod" and (_to_int(c) is None or len(list(c.subtree)) > 1):
                graph.flag(f"Cannot normalize quantity '{' '.join(t.text for t in c.subtree)}' for '{name}'",
                           clarify=True)
                return None
            if c.dep_ in ("nummod", "det", "amod", "quantmod") and _to_int(c) is not None:
                return _to_int(c)
        if vague or any(c.lower_ in VAGUE_QUANTITY for c in tok.children):
            graph.warnings.append(f"vague quantity for '{name}'; exact count not enforced")
            graph.flag(f"Exact count of '{name}' is unspecified")
            return None
        if tok.tag_ in ("NNS", "NNPS"):
            graph.warnings.append(f"plural '{tok.text}' without an explicit number; count not enforced")
            graph.flag(f"Exact count of '{name}' is unspecified")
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
            if first.i in self._excluded:
                i = j
                continue
            if length == 1 and first.pos_ not in ("ADP", "ADV"):
                i += 1
                continue

            subj, obj = self._bind_relation(doc, i, j)
            if subj is None or obj is None or subj.id == obj.id:
                graph.flag(f"Cannot bind relation '{doc[i:j].text}' in: {first.sent.text}",
                           clarify=rtype in VERIFIABLE_RELATIONS)
                i = j
                continue

            # include a directly preceding participle: "sitting next to"
            start = i
            if i > 0 and doc[i - 1].pos_ == "VERB" and doc[i - 1].tag_ in ("VBG", "VBN"):
                start = i - 1
            text = doc[start:j].text.lower()

            if self._ambiguous_endpoints(doc, subj, obj):
                graph.flag(f"Ambiguous attachment of '{text}' in: {first.sent.text}", clarify=True)
                i = j
                continue
            if rtype not in VERIFIABLE_RELATIONS:
                graph.flag(f"Unsupported relation: {subj.name} {text} {obj.name}")

            graph.relationships.append(Relationship(
                subject=subj.name, relation=text, object=obj.name, type=rtype,
                subject_id=subj.id, object_id=obj.id,
            ))
            i = j

    @staticmethod
    def _match_phrase(doc, i):
        for words, rtype in RELATION_PHRASES:
            span = doc[i:i + len(words)]
            if len(span) == len(words) and tuple(t.lower_ for t in span) == words:
                return len(words), rtype
        return None

    def _bind_relation(self, doc, start, end):
        """Use dependency endpoints within one sentence; never guess across clauses."""
        phrase = doc[start:end]
        sent = doc[start].sent
        # The reference object must be a direct complement of the relation phrase.
        targets = [t for t in sent if t.i >= end and t.i in self._head_to_obj
                   and t.head.i in range(start, end)
                   and t.dep_ in {"pobj", "obj", "obl"}]
        if len(targets) != 1:
            return None, None
        target = targets[0]
        # Walk outward from the phrase root: noun attachment or predicate subject.
        node = phrase.root.head
        visited = set()
        while node.i not in visited and sent.start <= node.i < sent.end:
            visited.add(node.i)
            if node.i in self._head_to_obj and node.i != target.i:
                return self._head_to_obj[node.i], self._head_to_obj[target.i]
            subjects = [t for t in node.children if t.dep_ in {"nsubj", "nsubjpass"}
                        and t.i in self._head_to_obj and t.i != target.i]
            # Fronted existential: "Left of a chair there is a ball".
            if not subjects:
                subjects = [t for t in node.children if t.dep_ == "attr"
                            and t.i in self._head_to_obj and t.i != target.i]
            if len(subjects) == 1:
                return self._head_to_obj[subjects[0].i], self._head_to_obj[target.i]
            node = node.head
        return None, None

    def _ambiguous_endpoints(self, doc, subj, obj):
        ids = {subj.id, obj.id}
        return any(any(c.i in self._head_to_obj for c in doc[i].conjuncts if c.i != i)
                   for i, o in self._head_to_obj.items() if o.id in ids)
