"""Independently specified schema and rewrite regressions; no model inference."""
from copy import deepcopy
import pytest

from modules.NLP.qwen import normalize_graph
from modules.feedback.semantic_guard import validate_rewrite, wording


def node(i, name, count=1, color=None):
    return dict(id=i, name=name, count=count, color=color, attributes=[color] if color else [])


def raw(objects, relations=(), context=()):
    return dict(objects=objects, relationships=[dict(subject_id=s,type=k,object_id=o) for s,k,o in relations],context=list(context))


@pytest.mark.parametrize("relation,text", [("left_of","left of"),("right_of","right of"),
                                          ("above","above"),("below","below"),
                                          ("behind","behind"),("in_front_of","in front of")])
def test_reversed_relation_rejected(relation,text):
    with pytest.raises(ValueError, match="direction"):
        normalize_graph(raw([node(1,"cup",2,"red"),node(2,"book",1,"blue")],[(2,relation,1)]),
                        f"Two red cups are positioned {text} a blue book.")


def test_reversed_same_class_binding_rejected():
    with pytest.raises(ValueError, match="direction"):
        normalize_graph(raw([node(1,"car",1,"red"),node(2,"car",1,"blue")],[(2,"left_of",1)]),
                        "A red car left of a blue car.")


def test_relative_fronted_relation_is_not_falsely_reversed():
    scene = normalize_graph(raw([node(1,"bottle",1,"green"),node(2,"apple",2,"red")],[(2,"left_of",1)]),
                            "A green bottle to the left of which are two red apples.")
    assert scene["relationships"][0]["subject"] == "apple"


def test_inverse_equivalent_direction_is_valid():
    scene=normalize_graph(raw([node(1,"bottle",1,"green"),node(2,"apple",2,"red")],[(1,"right_of",2)]),
                          "Two red apples left of a green bottle.")
    assert scene["relationships"][0]["object"]=="apple"


def test_color_is_separate_from_name():
    scene=normalize_graph(raw([node(1,"green bottle")]),"A green bottle.")
    assert scene["objects"][0]["name"]=="bottle"
    assert scene["objects"][0]["color"]=="green"


def test_color_word_cannot_replace_the_object_noun():
    wrong=node(1,"green",1,"green");wrong["attributes"]=["bottle","green"]
    with pytest.raises(ValueError,match="noun"):
        normalize_graph(raw([wrong]),"A green bottle.")


def test_single_color_attribute_normalized_into_field():
    obj=node(1,"bottle");obj["attributes"]=["green"]
    assert normalize_graph(raw([obj]),"A green bottle.")["objects"][0]["color"]=="green"


@pytest.mark.parametrize("name,singular,count",[("cups","cup",2),("people","person",2),("bottles","bottle",1)])
def test_noun_lemmas_normalized(name,singular,count):
    assert normalize_graph(raw([node(1,name,count)]),f"{count} {name}.")["objects"][0]["name"]==singular


@pytest.mark.parametrize("prompt",["Two red cups.","Exactly two red cups.","A single red cup."])
def test_wrong_explicit_quantity_rejected(prompt):
    wrong=2 if "single" in prompt else 1
    with pytest.raises(ValueError,match="[Cc]ount|quantity"):
        normalize_graph(raw([node(1,"cup",wrong,"red")]),prompt)


@pytest.mark.parametrize("prompt",["A red cup without a spoon.","No red cups.","A red or blue cup."])
def test_unrepresentable_negation_and_alternatives_require_clarification(prompt):
    with pytest.raises(ValueError):
        normalize_graph(raw([node(1,"cup",1,"red")]),prompt)


def test_invented_color_is_rejected():
    with pytest.raises(ValueError):
        normalize_graph(raw([node(1,"cup",1,"blue")]),"A red cup.")


def test_explicit_relation_cannot_silently_disappear():
    with pytest.raises(ValueError,match="relation"):
        normalize_graph(raw([node(1,"cup",2,"red"),node(2,"book",1,"blue")]),
                        "Two red cups left of a blue book.")


def test_object_cannot_silently_disappear():
    with pytest.raises(ValueError,match="[Mm]issing|[Dd]ropped"):
        normalize_graph(raw([node(1,"cup",2,"red")]),"Two red cups left of a blue book.")


def test_context_details_cannot_silently_disappear():
    with pytest.raises(ValueError,match="[Mm]issing|[Dd]ropped"):
        normalize_graph(raw([node(1,"cup",1,"red")]),"A red cup on a wooden table at sunset.")


def test_ambiguous_pronoun_does_not_silently_bind_to_one_object():
    with pytest.raises(ValueError,match="ambiguous"):
        normalize_graph(raw([node(1,"dog",1,"black"),node(2,"cat")],[(1,"next_to",2)]),
                        "A dog next to a cat. It is black.")


def test_cosmetic_placed_not_a_useful_rewrite():
    scene={"objects":[node(1,"cup",2,"red"),node(2,"book",1,"blue")]}
    assert wording("Two red cups left of a blue book.",scene)==wording("2 red cups are placed to the left of a blue book!",scene)


def test_context_article_variation_is_equivalent(monkeypatch):
    original="A red cup on a wooden table."
    scene=normalize_graph(raw([node(1,"cup",1,"red")],context=["on a wooden table"]),original)
    rewritten=deepcopy(scene);rewritten["context"]=["on the wooden table"]
    monkeypatch.setattr("modules.NLP.qwen.understand_prompt",lambda *a,**k: rewritten)
    validate_rewrite(original,scene,"On the wooden table is a red cup.",[])


def test_unknown_relationship_id_rejected():
    with pytest.raises(ValueError):
        normalize_graph(raw([node(1,"cup")],[(1,"left_of",99)]),"A cup.")


def test_bounded_understanding_retry_records_fallback(monkeypatch):
    from modules.feedback.transformer import _engine
    from modules.NLP.qwen import understand_prompt
    calls=[]
    def broken(payload,audit,**kwargs):
        calls.append(deepcopy(payload));audit["termination_reason"]="eos";return "not JSON"
    monkeypatch.setattr(_engine,"propose",broken)
    scene=understand_prompt("A red cup.")
    assert len(calls)==2 and "retry_instruction" in calls[1]
    assert scene["understanding"]["method"]=="validated_rule_fallback"
    assert scene["understanding"]["fallback_reason"]
