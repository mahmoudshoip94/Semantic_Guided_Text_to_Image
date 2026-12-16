"""CV evaluation engine tests. CPU only, no model downloads:
the detector is replaced by a fake one and images are drawn with Pillow.

Run from the project root:  python -m pytest -q tests/test_cv.py
"""
from PIL import Image, ImageDraw

from modules.CV.color import check_color
from modules.CV.detector import match_phrase, nms
from modules.CV.evaluator import ImageEvaluator
from modules.CV.output import FAIL, PASS, UNKNOWN, Detection, EvaluationReport, Check, rank_key
from modules.CV.relations import check_relation

W, H = 400, 200


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image, names):
        return [d for d in self.detections if d.label in names]


def canvas(*rects):
    """rects: (box, rgb). Grey background."""
    img = Image.new("RGB", (W, H), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    for box, rgb in rects:
        draw.rectangle(box, fill=rgb)
    return img


def scene(objects, relationships=(), context=()):
    return {"objects": list(objects), "relationships": list(relationships),
            "refined_prompt": "test", "context": list(context)}


def obj(i, name, count=1, color=None, attributes=None):
    attrs = attributes if attributes is not None else ([color] if color else [])
    return {"id": i, "name": name, "count": count, "color": color, "attributes": attrs}


def rel(subj, typ, o, verifiable=True):
    return {"subject": subj["name"], "relation": typ.replace("_", " "), "object": o["name"],
            "type": typ, "subject_id": subj["id"], "object_id": o["id"], "verifiable": verifiable}


def statuses(report):
    return {c.requirement: c.status for c in report.checks}


RED, GREEN, BLUE = (220, 30, 30), (30, 180, 40), (30, 60, 220)
LEFT_BOX, RIGHT_BOX = (20, 50, 120, 150), (280, 50, 380, 150)


# ---------------------------------------------------------------- helpers
def test_match_phrase_maps_detector_labels_back():
    names = ["traffic light", "car", "dog"]
    assert match_phrase("dog", names) == "dog"
    assert match_phrase("red car", names) == "car"
    assert match_phrase("light", names) == "traffic light"
    assert match_phrase("cat", names) is None


def test_nms_removes_duplicates_of_same_class_only():
    a = Detection("dog", (0, 0, 100, 100), 0.9)
    b = Detection("dog", (5, 5, 100, 100), 0.6)      # duplicate of a
    c = Detection("cat", (5, 5, 100, 100), 0.5)      # same place, other class
    kept = nms([a, b, c])
    assert a in kept and c in kept and b not in kept


def test_nested_boxes_remain_uncertain_instead_of_suppressing_an_instance():
    whole = Detection("fireplace", (0, 0, 200, 200), 0.6)
    part = Detection("fireplace", (20, 100, 90, 190), 0.3)      # fully inside, small IoU
    other = Detection("fireplace", (300, 0, 380, 100), 0.4)      # separate instance
    kept = nms([whole, part, other])
    assert part in kept and whole in kept and other in kept
    assert part.uncertain and whole.uncertain and not other.uncertain


# ---------------------------------------------------------------- colour
def test_color_pass_and_fail():
    img = canvas((LEFT_BOX, RED))
    assert check_color(img, LEFT_BOX, "red").status == PASS
    result = check_color(img, LEFT_BOX, "blue")
    assert result.status == FAIL and result.dominant == "red"


def test_color_synonym_and_unsupported_word():
    img = canvas((LEFT_BOX, (150, 150, 150)))
    assert check_color(img, LEFT_BOX, "grey").status == PASS
    assert check_color(img, LEFT_BOX, "beige").status == UNKNOWN


def test_color_half_and_half_is_not_a_fail():
    img = canvas(((20, 50, 70, 150), RED), ((70, 50, 120, 150), BLUE))
    assert check_color(img, LEFT_BOX, "blue").status in (PASS, UNKNOWN)


# ---------------------------------------------------------------- relations
def test_left_right_above_below():
    left, right = Detection("a", LEFT_BOX, 0.9), Detection("b", RIGHT_BOX, 0.9)
    size = (W, H)
    assert check_relation("left_of", [left], [right], size)[0] == PASS
    assert check_relation("right_of", [left], [right], size)[0] == FAIL
    top, bottom = Detection("a", (100, 0, 150, 40), 0.9), Detection("b", (100, 150, 150, 200), 0.9)
    assert check_relation("above", [top], [bottom], size)[0] == PASS
    assert check_relation("below", [top], [bottom], size)[0] == FAIL


def test_relation_unknown_when_too_close_or_missing():
    a, b = Detection("a", (100, 50, 150, 150), 0.9), Detection("b", (102, 50, 152, 150), 0.9)
    assert check_relation("left_of", [a], [b], (W, H))[0] == UNKNOWN
    assert check_relation("left_of", [], [b], (W, H))[0] == UNKNOWN
    assert check_relation("next_to", [a], [b], (W, H))[0] == UNKNOWN


# ---------------------------------------------------------------- full evaluator
def evaluator(detections):
    return ImageEvaluator(detector=FakeDetector(detections), use_clip=False)


def test_all_requirements_pass():
    apple, bottle = obj(0, "apple", 2, "red"), obj(1, "bottle", 1, "green")
    img = canvas(((20, 50, 60, 90), RED), ((70, 50, 110, 90), RED), (RIGHT_BOX, GREEN))
    dets = [Detection("apple", (20, 50, 60, 90), 0.8), Detection("apple", (70, 50, 110, 90), 0.7),
            Detection("bottle", RIGHT_BOX, 0.9)]
    report = evaluator(dets).evaluate(img, scene([apple, bottle], [rel(apple, "left_of", bottle)]))
    assert all(s == PASS for s in statuses(report).values()), report.to_dict()
    assert report.all_passed and report.score == 1.0


def test_proposal_example_missing_apple_and_wrong_bottle_color():
    """Proposal §07 table: 1 apple instead of 2, blue bottle instead of green."""
    apple, bottle = obj(0, "apple", 2, "red"), obj(1, "bottle", 1, "green")
    img = canvas(((20, 50, 60, 90), RED), (RIGHT_BOX, BLUE))
    dets = [Detection("apple", (20, 50, 60, 90), 0.8), Detection("bottle", RIGHT_BOX, 0.9)]
    report = evaluator(dets).evaluate(img, scene([apple, bottle], [rel(apple, "left_of", bottle)]))
    s = statuses(report)
    assert s["apple count = 2"] == FAIL
    assert s["bottle count = 1"] == PASS
    assert s["bottle is green"] == FAIL
    # One red apple cannot verify the color of both originally required instances.
    assert s["apple is red"] == UNKNOWN
    assert s["apple left of bottle"] == UNKNOWN  # proposal: missing apple -> no full pass
    assert not report.all_passed and 0 < report.score < 1


def test_missing_object_and_weak_detection():
    dog, car = obj(0, "dog"), obj(1, "car")
    dets = [Detection("car", RIGHT_BOX, 0.30)]   # weak only
    s = statuses(evaluator(dets).evaluate(canvas(), scene([dog, car])))
    # No detection is insufficient evidence of absence.
    assert s["dog present"] == UNKNOWN
    assert s["car present"] == UNKNOWN


def test_unverifiable_things_are_listed_not_scored():
    dog = obj(0, "dog", attributes=["small", "brown"], color="brown")
    car = obj(1, "car", color="red")
    img = canvas((LEFT_BOX, (110, 60, 20)), (RIGHT_BOX, RED))
    dets = [Detection("dog", LEFT_BOX, 0.9), Detection("car", RIGHT_BOX, 0.9)]
    report = evaluator(dets).evaluate(
        img, scene([dog, car], [rel(dog, "next_to", car, verifiable=False)], ["at sunset"]))
    assert "dog: small" in report.unverified
    assert "dog next to car" in report.unverified
    assert "at sunset" in report.unverified
    assert all(c.kind != "relation" for c in report.checks)
    assert report.coverage < 1


def test_two_objects_same_name_different_colors():
    red_car, blue_car = obj(0, "car", color="red"), obj(1, "car", color="blue")
    img = canvas((LEFT_BOX, RED), (RIGHT_BOX, BLUE))
    dets = [Detection("car", LEFT_BOX, 0.9), Detection("car", RIGHT_BOX, 0.9)]
    report = evaluator(dets).evaluate(img, scene([red_car, blue_car], [rel(red_car, "left_of", blue_car)]))
    s = statuses(report)
    assert s["car count = 2"] == PASS
    assert s["car is red"] == PASS and s["car is blue"] == PASS
    assert s["car left of car"] == PASS          # uses the red instance vs the blue instance


def test_rank_key_prefers_more_passes():
    good = EvaluationReport(checks=[Check("presence", "a", "", PASS)], clip_score=20)
    bad = EvaluationReport(checks=[Check("presence", "a", "", FAIL)], clip_score=35)
    assert max([bad, good], key=rank_key) is good


def test_report_json_shape():
    report = evaluator([]).evaluate(canvas(), scene([obj(0, "dog")]))
    d = report.to_dict()
    for key in ("score", "all_passed", "checks", "unverified", "detections", "clip_score", "coverage"):
        assert key in d
