"""Qwen extracts meaning; deterministic graph comparison protects immutable facts."""
from collections import Counter
from copy import deepcopy
import re

MAPPING_LIMIT = 4096


def normalized_prompt(text):
    return re.sub(r"\W+", " ", text.casefold()).strip()


def _word(text):
    return " ".join(text.casefold().split()).replace("grey", "gray")


def _object_signature(obj):
    color = _word(obj["color"]) if obj.get("color") else None
    attrs = {_word(a) for a in obj.get("attributes", [])}
    attrs.discard(color)
    return (_word(obj["name"]), obj.get("count"), color, tuple(sorted(attrs)))


def _canonical(scene):
    objects = {o["id"]: _object_signature(o) for o in scene["objects"]}
    relations = set()
    for r in scene.get("relationships", []):
        s, o, kind = r["subject_id"], r["object_id"], r["type"]
        if kind in {"right_of", "below"}:
            s, o = o, s
            kind = "left_of" if kind == "right_of" else "above"
        if kind in {"next_to", "near"}:
            # Symmetric edges are checked in both directions by the matcher.
            relations.add((o, kind, s))
        relations.add((s, kind, o))
    return objects, relations, {re.sub(r"\b(?:a|an|the)\s+", "", _word(c)).strip(" .")
                                for c in scene.get("context", [])}


def wording(text, scene=None):
    # Normalize cosmetic changes without treating exact quantities as new facts.
    from modules.NLP.extractor import NUMBER_WORDS
    from .correction import _plural
    for obj in (scene or {}).get("objects", []):
        name = obj["name"]
        text = re.sub(r"\b" + re.escape(_plural(name, 2)) + r"\b", name, text, flags=re.I)
    tokens = re.findall(r"\w+", text.casefold())
    ignored = {"a", "an", "the", "is", "are", "be", "being", "positioned", "located", "placed", "exactly",
               "to", "scene", "image", "shows", "depicts", "contains", "there"}
    return tuple(str(NUMBER_WORDS.get(t, 1 if t == "single" else t)) for t in tokens if t not in ignored)


def _map_objects(original, rewritten):
    """Bounded, bijective graph matching also handles repeated identical objects."""
    left, left_edges, _ = original
    right, right_edges, _ = rewritten
    choices = {rid: [oid for oid, facts in left.items() if facts == right[rid]] for rid in right}
    order = sorted(right, key=lambda rid: (len(choices[rid]), -sum(rid in (s, o) for s, _, o in right_edges)))
    mapping, used = {}, set()
    visited = 0
    exhausted = False

    def search(index):
        nonlocal visited, exhausted
        visited += 1
        if visited > MAPPING_LIMIT:
            exhausted = True
            return None
        if index == len(order):
            mapped = {(mapping[s], kind, mapping[o]) for s, kind, o in right_edges}
            return dict(mapping) if mapped == left_edges else None
        rid = order[index]
        for oid in choices[rid]:
            if oid in used:
                continue
            mapping[rid] = oid
            used.add(oid)
            partial = {(mapping[s], kind, mapping[o]) for s, kind, o in right_edges if s in mapping and o in mapping}
            if partial <= left_edges:
                result = search(index + 1)
                if result is not None:
                    return result
            used.remove(oid)
            del mapping[rid]
            if exhausted:
                break
        return None

    return search(0), exhausted


def validate_rewrite(original_prompt, scene, corrected_prompt, attempted_prompts, diagnostics=None,
                     require_useful=False):
    from modules.NLP.qwen import understand_prompt
    from modules.NLP.output import require_generation_ready
    details = diagnostics if diagnostics is not None else {}
    require_generation_ready(scene, original_prompt)
    details["original_graph"] = deepcopy(scene)
    if normalized_prompt(corrected_prompt) in {normalized_prompt(p) for p in attempted_prompts}:
        raise ValueError("Duplicate generation prompt")
    if require_useful and any(wording(corrected_prompt, scene) == wording(p, scene) for p in attempted_prompts):
        raise ValueError("Cosmetic-only rewrite; change failure-focused wording or structure")
    candidate = understand_prompt(corrected_prompt, allow_fallback=False)
    details["rewritten_graph"] = deepcopy(candidate)
    original, rewritten = _canonical(scene), _canonical(candidate)
    same_objects = Counter(original[0].values()) == Counter(rewritten[0].values())
    mapping, exhausted = _map_objects(original, rewritten) if same_objects else (None, False)
    details.update(equivalent=bool(same_objects and mapping is not None and original[2] == rewritten[2]),
                   mapping_limit_reached=exhausted,
                   context_preserved=original[2] == rewritten[2], objects_preserved=same_objects)
    if not details["equivalent"]:
        raise ValueError("Rewrite changes objects, counts, attributes, relationships or context")
    return details
