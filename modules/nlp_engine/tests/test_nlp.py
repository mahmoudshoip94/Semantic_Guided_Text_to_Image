import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_nlp import SemanticParser  # noqa: E402
from semantic_nlp.validator import validate  # noqa: E402


@pytest.fixture(scope="module")
def parser():
    return SemanticParser()


def objs(d):
    return {o["name"]: o for o in d["objects"]}


def test_contract_example_from_brief(parser):
    d = parser.parse("A small brown dog sitting next to a red car.")
    assert [(o["id"], o["name"], o["attributes"]) for o in d["objects"]] == [
        (1, "dog", ["small", "brown"]),
        (2, "car", ["red"]),
    ]
    rel = d["relationships"][0]
    assert (rel["subject"], rel["relation"], rel["object"]) == ("dog", "sitting next to", "car")
    assert d["refined_prompt"] == "A small brown dog sitting next to a red car."


def test_proposal_walkthrough_prompt(parser):
    d = parser.parse("Two red apples to the left of a green bottle on a wooden table.")
    o = objs(d)
    assert o["apple"]["count"] == 2 and o["apple"]["color"] == "red"
    assert o["bottle"]["count"] == 1 and o["bottle"]["color"] == "green"
    assert o["table"]["attributes"] == ["wooden"]
    types = {(r["subject"], r["type"], r["object"]) for r in d["relationships"]}
    assert ("apple", "left_of", "bottle") in types
    assert ("bottle", "on", "table") in types
    verifiable = {r["type"]: r["verifiable"] for r in d["relationships"]}
    assert verifiable["left_of"] is True and verifiable["on"] is False
    assert d["refined_prompt"] == "Two red apples to the left of a green bottle on a wooden table."


@pytest.mark.parametrize("prompt,rel_type", [
    ("A cat to the right of a dog.", "right_of"),
    ("A lamp above a sofa.", "above"),
    ("A rug under a table.", "below"),
    ("A bird on top of a tree.", "on"),
    ("A boy in front of a house.", "in_front_of"),
    ("A cat behind a fence.", "behind"),
    ("A cat on the left side of a dog.", "left_of"),
])
def test_relation_normalisation(parser, prompt, rel_type):
    d = parser.parse(prompt)
    assert [r["type"] for r in d["relationships"]] == [rel_type]


@pytest.mark.parametrize("prompt,name,count", [
    ("Three cats", "cat", 3),
    ("5 birds", "bird", 5),
    ("A dog", "dog", 1),
    ("The dog", "dog", 1),
])
def test_counts(parser, prompt, name, count):
    assert objs(parser.parse(prompt))[name]["count"] == count


def test_plural_without_number_is_flagged_not_guessed(parser):
    d = parser.parse("Cats on a sofa.")
    assert objs(d)["cat"]["count"] is None
    assert any("plural" in w for w in d["warnings"])


def test_vague_quantity_is_flagged(parser):
    d = parser.parse("Several dogs next to a car.")
    assert objs(d)["dog"]["count"] is None
    assert any("vague" in w for w in d["warnings"])


def test_attribute_binding_not_swapped(parser):
    d = parser.parse("A red apple and a green bottle.")
    o = objs(d)
    assert o["apple"]["attributes"] == ["red"]
    assert o["bottle"]["attributes"] == ["green"]
    # reordered paraphrase keeps the binding
    d2 = parser.parse("A green bottle and a red apple.")
    o2 = objs(d2)
    assert o2["apple"]["color"] == "red" and o2["bottle"]["color"] == "green"


def test_predicative_adjective(parser):
    d = parser.parse("The car is red.")
    assert objs(d)["car"]["attributes"] == ["red"]


def test_multiple_colors_left_unconstrained(parser):
    d = parser.parse("A red and blue car.")
    assert objs(d)["car"]["color"] is None
    assert any("colours" in w for w in d["warnings"])


def test_negation_is_flagged(parser):
    d = parser.parse("A street without cars.")
    assert any("negation" in w for w in d["warnings"])


def test_no_objects_requests_clarification(parser):
    d = parser.parse("Beautiful and calm.")
    assert d["objects"] == [] and d["needs_clarification"] is True


def test_ambiguous_attachment_flagged(parser):
    d = parser.parse("A cat and a dog next to a tree.")
    assert any("ambiguous attachment" in w for w in d["warnings"])


def test_descriptive_prompt_falls_back_to_original(parser):
    prompt = ("A cinematic photograph of a futuristic city at sunset, highly detailed "
              "architecture, realistic lighting, atmospheric perspective, 4K photography.")
    d = parser.parse(prompt)
    assert d["refined_prompt"] == prompt  # nothing dropped
    assert "city" in objs(d)


def test_nothing_invented(parser):
    for p in ["A small brown dog sitting next to a red car.",
              "Two red apples to the left of a green bottle on a wooden table.",
              "Three cats and some dogs."]:
        assert validate(parser.parse(p), p) == []


def test_validator_catches_bad_graphs():
    bad = {
        "objects": [{"id": 1, "name": "dog", "attributes": [], "count": 0},
                    {"id": 1, "name": "car", "attributes": [], "count": 1}],
        "relationships": [{"subject_id": 1, "object_id": 9, "relation": "x", "type": "flies_over"}],
        "refined_prompt": "",
    }
    errors = validate(bad)
    assert any("duplicate" in e for e in errors)
    assert any("non-positive" in e for e in errors)
    assert any("unknown endpoint" in e for e in errors)
    assert any("unsupported relation" in e for e in errors)
    assert any("refined_prompt" in e for e in errors)


def test_empty_prompt_raises(parser):
    with pytest.raises(ValueError):
        parser.parse("   ")


def test_compound_noun_traffic_light_is_an_object(parser):
    d = parser.parse("A traffic light above three black cars.")
    assert "traffic light" in objs(d)
    assert [(r["subject"], r["type"], r["object"]) for r in d["relationships"]] == [
        ("traffic light", "above", "car")]


def test_refined_prompt_never_reorders_or_changes_meaning(parser):
    p = "Two dogs and a cat on a wooden bench"
    assert parser.parse(p)["refined_prompt"] == p + "."
    p2 = "a bowl of oranges on a table"
    assert parser.parse(p2)["refined_prompt"] == "A bowl of oranges on a table."
