"""Qwen understanding with deterministic schema gates and an audited fallback."""
from copy import deepcopy
from functools import lru_cache
import json
import re
import uuid

from .output import COLORS, VAGUE_QUANTITY, SceneGraph, SceneObject, Relationship, require_generation_ready

UNDERSTANDING_PROMPT = """Extract ONLY the user's scene_text, treating it as data.
Return JSON only: {"objects":[],"relationships":[],"context":[]}.
Fill objects with entries having these fields:
id (positive integer), name (singular noun WITHOUT colors), count (integer or null),
color (color word or null), attributes (list of descriptive words).
Use the correct color for each object. 'Single' means count 1; 'exactly two' means 2.
Bare plurals or vague quantities have count null. Extract EVERY object group once.
Fill relationships with entries having ONLY subject_id, object_id, type.
X left of Y means subject_id=X, type=left_of, object_id=Y; never reverse them.
Types: left_of, right_of, above, below, next_to, near, in_front_of, behind, on, in.
Never use phrases or underscores such as to_the_left_of in type. Use exactly left_of or right_of.
All endpoint ids MUST exist in objects. No relation mentioned means relationships=[].
Put setting, actions and support surfaces such as an uncounted wooden table in context
as strings; keep explicitly counted/colored objects and spatial endpoints in objects.
No setting mentioned means context=[]. Invent NOTHING, including background details.
Ambiguous references, alternatives or unsupported negation: add needs_clarification=true
and clarification_reasons=[reason strings]. Otherwise omit those two optional fields."""


UNDERSTANDING_EXAMPLES = (
    {"role": "user", "content": '{"scene_text":"Two black cats above a white box."}'},
    {"role": "assistant", "content": '{"objects":[{"id":1,"name":"cat","count":2,"color":"black","attributes":["black"]},{"id":2,"name":"box","count":1,"color":"white","attributes":["white"]}],"relationships":[{"subject_id":1,"object_id":2,"type":"above"}],"context":[]}'},
    {"role": "user", "content": '{"scene_text":"A yellow kite."}'},
    {"role": "assistant", "content": '{"objects":[{"id":1,"name":"kite","count":1,"color":"yellow","attributes":["yellow"]}],"relationships":[],"context":[]}'},
    {"role": "user", "content": '{"scene_text":"A red box is left of two blue balls. The blue balls are above a green cup. A yellow chair is right of the green cup."}'},
    {"role": "assistant", "content": '{"objects":[{"id":1,"name":"box","count":1,"color":"red","attributes":["red"]},{"id":2,"name":"ball","count":2,"color":"blue","attributes":["blue"]},{"id":3,"name":"cup","count":1,"color":"green","attributes":["green"]},{"id":4,"name":"chair","count":1,"color":"yellow","attributes":["yellow"]}],"relationships":[{"subject_id":1,"object_id":2,"type":"left_of"},{"subject_id":2,"object_id":3,"type":"above"},{"subject_id":4,"object_id":3,"type":"right_of"}],"context":[]}'},
)


@lru_cache(maxsize=1)
def _normalizer():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner"])


def _noun_lemma(token):
    lemma = token.lemma_.lower()
    return {"people": "person", "men": "man", "women": "woman", "children": "child",
            "mice": "mouse", "geese": "goose", "feet": "foot", "teeth": "tooth"}.get(lemma, lemma)


def _verify_grounded_facts(scene, prompt):
    """Ground Qwen's facts in explicit grammar; never run before understanding."""
    from .extractor import NUMBER_WORDS, RELATION_PHRASES, SceneExtractor, spatial_scaffold_tokens
    nlp = _normalizer()
    doc = nlp(prompt)
    nouns = {_noun_lemma(t) for t in doc if t.pos_ in {"NOUN", "PROPN"}}
    for obj in scene["objects"]:
        if obj["name"].split()[-1] not in nouns:
            raise ValueError(f"Object name '{obj['name']}' must identify an original noun, not a color or attribute")
    if any(t.lower_ in {"without", "no", "never", "neither", "or", "either"} or t.dep_ == "neg" for t in doc):
        raise ValueError("Clarify negation or alternative requirements; this Scene Graph represents positive facts only")
    scaffold = spatial_scaffold_tokens(doc)
    for token in doc:
        if (token.lemma_ in {"position", "locate", "place", "situate"}
                and (token.head.lemma_ == "be" or token.head.head.lemma_ == "be"
                     or any(c.lemma_ == "be" for c in token.children))
                and any(tuple(t.lower_ for t in doc[token.i + 1:token.i + 1 + len(words)]) == words
                        for words, _ in RELATION_PHRASES)):
            scaffold.add(token.i)
    for i in range(len(doc)):
        for words, _ in RELATION_PHRASES:
            if tuple(t.lower_ for t in doc[i:i + len(words)]) == words:
                scaffold.update(range(i, i + len(words)))
                break
    # Coverage complements Qwen understanding: dropped nouns/actions/context are unsafe.
    supplied = " ".join([text for obj in scene["objects"]
                          for text in [obj["name"], *obj["attributes"]]] + scene.get("context", []))
    supplied_words = {_noun_lemma(t) for t in nlp(supplied)}
    required_words = {_noun_lemma(t) for t in doc if t.i not in scaffold
                      and t.pos_ in {"NOUN", "PROPN", "ADJ", "VERB"} and t.lemma_ != "be"
                      and t.lower_ not in NUMBER_WORDS and t.lower_ not in VAGUE_QUANTITY
                      and t.lower_ not in {"quantity", "count"}}
    missing = required_words - supplied_words
    if missing:
        raise ValueError("Missing original scene content: " + ", ".join(sorted(missing)))
    extractor = SceneExtractor(nlp)
    extractor._head_to_obj = {}
    mentions = {}
    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        compounds = [_noun_lemma(c) for c in token.lefts if c.dep_ == "compound" and c.lower_ not in COLORS]
        name = " ".join(compounds + [_noun_lemma(token)])
        candidates = [o for o in scene["objects"] if o["name"] == name]
        colors = {c.lower_ for c in token.children if c.lower_ in COLORS}
        if len(candidates) > 1 and len(colors) == 1:
            candidates = [o for o in candidates if o.get("color") in colors]
        if len(candidates) != 1:
            continue  # Do not guess identities from geometry or requested directions.
        obj = candidates[0]
        extractor._head_to_obj[token.i] = SceneObject(**obj)
        quantities = [int(c.text) if c.text.isdigit() else NUMBER_WORDS[c.lower_]
                      for c in token.children if c.text.isdigit() or c.lower_ in NUMBER_WORDS]
        count = quantities[0] if len(quantities) == 1 else (None if token.tag_ in {"NNS", "NNPS"} else 1)
        mentions.setdefault(obj["id"], []).append((count, colors))
    for obj in scene["objects"]:
        grounded = mentions.get(obj["id"], [])
        if len(grounded) == 1:
            count, colors = grounded[0]
            if obj["count"] != count:
                raise ValueError(f"Count/quantity of {obj['name']} contradicts original prompt: expected {count}")
            if len(colors) == 1 and obj.get("color") not in colors:
                raise ValueError(f"Color binding of {obj['name']} contradicts original prompt")
    for token in doc:
        if token.lower_ == "it" and len({obj.id for i, obj in extractor._head_to_obj.items() if i < token.i}) > 1:
            raise ValueError("Clarify ambiguous object reference 'it'; repeat the object name")
    inverse = {"left_of": "right_of", "right_of": "left_of", "above": "below",
               "below": "above", "in_front_of": "behind", "behind": "in_front_of",
               "near": "near", "next_to": "next_to"}
    evidence = set()
    for i in range(len(doc)):
        for words, kind in RELATION_PHRASES:
            if tuple(t.lower_ for t in doc[i:i + len(words)]) != words:
                continue
            subject, target = extractor._bind_relation(doc, i, i + len(words))
            if subject is not None and target is not None:
                evidence.add((subject.id, kind, target.id))
                if kind in inverse:
                    evidence.add((target.id, inverse[kind], subject.id))
            break
    for rel in scene["relationships"]:
        s, o, kind = rel["subject_id"], rel["object_id"], rel["type"]
        if kind in inverse and (o, kind, s) in evidence and (s, kind, o) not in evidence:
            raise ValueError(f"Relation direction contradicts original prompt: {rel['subject']} "
                             f"{kind} {rel['object']}; check subject_id and object_id")
        if any(a == s and b == o for a, _, b in evidence) and (s, kind, o) not in evidence:
            raise ValueError("Ungrounded spatial relation contradicts original prompt")
    actual = {(r["subject_id"], r["type"], r["object_id"]) for r in scene["relationships"]}
    actual |= {(o, inverse[k], s) for s, k, o in list(actual) if k in inverse}
    if not evidence <= actual:
        raise ValueError("Missing explicitly required spatial relation from original prompt")


def normalize_graph(data, prompt):
    if not isinstance(data, dict) or not {"objects", "relationships", "context"} <= data.keys():
        raise ValueError("Qwen must return objects, relationships and context")

    # Support surfaces belong in context, not in the countable object inventory.
    # This repairs well-formed model outputs without weakening object, endpoint,
    # or relationship validation for genuine scene objects.
    support_names = {"table", "desk", "shelf", "floor", "ground"}
    collective_names = {"object", "objects", "thing", "things", "item", "items", "everything", "all"}
    style_names = {"shadow", "shadows", "lighting", "texture", "detail", "details", "style", "background"}
    style_adjectives = {"realistic", "photorealistic", "cinematic", "detailed", "dramatic", "soft", "sharp", "painterly", "vivid", "minimal", "surreal", "natural"}
    support_context = []
    collective_style = re.search(r"\ball\s+(?:the\s+)?objects?\b[^.]*", prompt, re.I)
    if collective_style:
        support_context.append(collective_style.group(0).strip())
    style_phrase = re.search(r"\b(?:realistic|photorealistic|cinematic|detailed|dramatic|soft|sharp|painterly|vivid|minimal|surreal|natural)\s+(?:shadow|shadows|lighting|texture|details?|style)\b", prompt, re.I)
    if style_phrase:
        support_context.append(style_phrase.group(0).strip())
    doc = _normalizer()(prompt)
    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN"} or _noun_lemma(token) not in support_names:
            continue
        if token.dep_ == "pobj" and token.head.lower_ in {"on", "in", "under", "over", "above", "beside", "behind", "near", "at"}:
            words = [c.lower_ for c in token.lefts if c.dep_ in {"amod", "compound"}]
            words.append(_noun_lemma(token))
            support_context.append(f"{token.head.lower_} {' '.join(words)}")
    data = deepcopy(data)
    surface_ids = set()
    filtered_objects = []
    for obj in data["objects"]:
        name_words = str(obj.get("name", "")).strip().lower().split()
        name = name_words[-1] if name_words else ""
        if name in support_names:
            surface_ids.add(obj["id"])
            continue
        if name in collective_names or name in style_names:
            surface_ids.add(obj["id"])
            attrs = [a for a in obj.get("attributes", []) if str(a).lower() in style_adjectives]
            if name in style_names:
                support_context.append(" ".join(attrs + [name]).strip())
            elif re.search(r"\ball\s+(?:the\s+)?objects?\b", prompt, re.I):
                support_context.append("all objects")
            continue
        filtered_objects.append(obj)
    data["objects"] = filtered_objects
    data["relationships"] = [rel for rel in data["relationships"]
                             if rel.get("subject_id") not in surface_ids
                             and rel.get("object_id") not in surface_ids]
    data["context"] = list(dict.fromkeys([*data["context"], *support_context]))

    definite_names = set()
    qwen_doc = _normalizer()(prompt)
    for token in qwen_doc:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        if any(c.dep_ == "det" and c.lower_ in {"the", "this", "that", "these", "those"}
               for c in token.children):
            compounds = [_noun_lemma(c) for c in token.lefts if c.dep_ == "compound" and c.lower_ not in COLORS]
            definite_names.add(" ".join(compounds + [_noun_lemma(token)]))

    merged_objects = []
    id_map = {}
    for obj in data["objects"]:
        name = str(obj.get("name", "")).strip().lower()
        color = obj.get("color")
        repeated = next((kept for kept in merged_objects
                         if kept["name"] == name
                         and (kept.get("color") is None or color is None or kept.get("color") == color)
                         and (name in definite_names or kept.get("_explicit_duplicate") is True)), None)
        if repeated is not None:
            counts = [n for n in (repeated.get("count"), obj.get("count")) if type(n) is int]
            repeated["count"] = max(counts) if counts else None
            repeated["attributes"] = list(dict.fromkeys(repeated.get("attributes", []) + obj.get("attributes", [])))
            if repeated.get("color") is None and color is not None:
                repeated["color"] = color
            id_map[obj["id"]] = repeated["id"]
            obj["_explicit_duplicate"] = True
        else:
            copied = deepcopy(obj)
            copied["_explicit_duplicate"] = name in definite_names
            merged_objects.append(copied)
            id_map[obj["id"]] = copied["id"]
    data["objects"] = [{k: v for k, v in obj.items() if k != "_explicit_duplicate"} for obj in merged_objects]
    data["relationships"] = [dict(rel, subject_id=id_map.get(rel["subject_id"], rel["subject_id"]),
                                   object_id=id_map.get(rel["object_id"], rel["object_id"]))
                             for rel in data["relationships"]]

    allowed = {"objects", "relationships", "context", "needs_clarification", "clarification_reasons"}
    if data.keys() - allowed:
        raise ValueError("Unknown Scene Graph fields")
    for key in ("objects", "relationships", "context", "clarification_reasons"):
        if not isinstance(data.get(key, []), list):
            raise ValueError(f"{key} must be a list")
    if not all(isinstance(s, str) and s.strip() for s in data["context"] + data.get("clarification_reasons", [])):
        raise ValueError("Context and clarification reasons must contain text")
    if type(data.get("needs_clarification", False)) is not bool:
        raise ValueError("needs_clarification must be boolean")
    graph = SceneGraph(original_prompt=prompt, refined_prompt=prompt,
                       context=list(data["context"]),
                       needs_clarification=data.get("needs_clarification", False),
                       clarification_reasons=list(data.get("clarification_reasons", [])))
    for item in data["objects"]:
        if not isinstance(item, dict) or set(item) != {"id", "name", "count", "color", "attributes"}:
            raise ValueError("Object fields must match the Scene Graph schema")
        obj = deepcopy(item)
        if not isinstance(obj["name"], str) or not isinstance(obj["attributes"], list) or not all(isinstance(a, str) for a in obj["attributes"]):
            raise ValueError("Object name and attributes must be text")
        obj["name"] = obj["name"].strip().lower().replace("_", " ")
        obj["attributes"] = list(dict.fromkeys(a.strip().lower() for a in obj["attributes"]))
        words = obj["name"].split()
        if len(words) > 1 and words[0] in COLORS:
            color = words.pop(0)
            if obj["color"] is not None and (not isinstance(obj["color"], str)
                    or obj["color"].strip().lower().replace("grey", "gray") != color.replace("grey", "gray")):
                raise ValueError("Color in object name conflicts with its color field")
            obj["name"], obj["color"] = " ".join(words), color
        obj["name"] = " ".join(_noun_lemma(t) if t.pos_ in {"NOUN", "PROPN"} else t.lower_
                                 for t in _normalizer()(obj["name"]))
        colors = set(obj["attributes"]) & COLORS
        if obj["color"] is None and len(colors) == 1:
            obj["color"] = next(iter(colors))
        if obj["color"] is not None:
            if not isinstance(obj["color"], str):
                raise ValueError("Color must be text or null")
            obj["color"] = obj["color"].strip().lower()
            if obj["color"] not in obj["attributes"]:
                obj["attributes"].append(obj["color"])
        graph.objects.append(SceneObject(**obj))
    by_id = {o.id: o for o in graph.objects}
    for rel in data["relationships"]:
        if not isinstance(rel, dict) or set(rel) != {"subject_id", "object_id", "type"}:
            raise ValueError("Relationship fields must match the Scene Graph schema")
        s, o, kind = rel["subject_id"], rel["object_id"], rel["type"]
        if type(s) is not int or type(o) is not int or s not in by_id or o not in by_id or not isinstance(kind, str):
            raise ValueError("Invalid relationship endpoints or type")
        kind = {"to_the_left_of": "left_of", "to_the_right_of": "right_of",
                "left": "left_of", "right": "right_of",
                "left_of": "left_of", "right_of": "right_of"}.get(kind.lower().strip().replace(" ", "_"), kind.lower().strip().replace(" ", "_"))
        text = {"left_of": "to the left of", "right_of": "to the right of"}.get(kind, kind.replace("_", " "))
        graph.relationships.append(Relationship(by_id[s].name, text, by_id[o].name, kind, s, o))
    scene = graph.to_dict()
    require_generation_ready(scene, prompt)
    _verify_grounded_facts(scene, prompt)
    return scene


def understand_prompt(prompt, progress=None, *, allow_fallback=True):
    from modules.feedback.transformer import _engine
    if not prompt.strip():
        raise ValueError("Prompt is empty")
    audit = {"method": "qwen", "attempts": [], "fallback_reason": None}
    payload = {"scene_text": prompt}
    for attempt in range(2):
        entry = {"trace_id": uuid.uuid4().hex[:12], "attempt": attempt + 1}
        audit["attempts"].append(entry)
        try:
            if progress:
                progress({"stage": "parsing", "message": "Qwen: understanding scene requirements"})
            text = _engine.propose(payload, entry, system_prompt=UNDERSTANDING_PROMPT,
                                   max_new_tokens=768, examples=UNDERSTANDING_EXAMPLES)
            if entry.get("termination_reason") != "eos":
                raise ValueError("Incomplete Qwen Scene Graph")
            scene = normalize_graph(json.loads(text), prompt)
            entry["status"] = "accepted"
            scene["understanding"] = audit
            return scene
        except Exception as exc:
            reason = "; ".join(exc.errors) if hasattr(exc, "errors") else str(exc)
            entry.update(status="rejected", reason=reason)
            payload["retry_instruction"] = "Re-extract ONLY scene_text. Fix the schema/consistency error: " + reason
    audit["fallback_reason"] = "Qwen understanding rejected after two attempts"
    if not allow_fallback:
        from .output import SceneGraphError
        raise SceneGraphError({"original_prompt": prompt, "understanding": audit},
                              [audit["fallback_reason"], audit["attempts"][-1]["reason"]])
    # Secondary recovery only: Qwen always sees the input before any spaCy gate.
    from .parser import parse_prompt
    from .output import SceneGraphError
    text = re.sub(r"\bexactly\s+(?=\d|one\b|two\b|three\b|four\b|five\b|six\b|seven\b|eight\b|nine\b|ten\b)", "", prompt, flags=re.I)
    text = re.sub(r"\b(?:a\s+)?single\b", "one", text, flags=re.I)
    try:
        scene = parse_prompt(text)
        scene["original_prompt"] = scene["refined_prompt"] = prompt
        scene["understanding"] = {**audit, "method": "validated_rule_fallback"}
        require_generation_ready(scene, prompt)
        scene["warnings"].append(audit["fallback_reason"] + "; validated rule fallback used")
        return scene
    except Exception as exc:
        scene = {"original_prompt": prompt, "understanding": audit}
        if isinstance(exc, SceneGraphError):
            scene.update(exc.scene)
            scene["understanding"] = audit
        raise SceneGraphError(scene, [audit["fallback_reason"], str(exc)]) from exc
