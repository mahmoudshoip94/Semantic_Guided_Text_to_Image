"""Feedback loop and evaluation tests. No GPU and no downloads (needs en_core_web_sm)."""
import csv
import json

from PIL import Image

from evaluation import make_review, run_ablation, summarize
from modules.CV.evaluator import ImageEvaluator
from modules.CV.output import Detection
from modules.feedback.correction import build_correction
from modules.feedback.correction import CorrectionPlan
from modules.feedback.loop import run_variant
from modules.NLP.parser import parse_prompt

PROMPT = "Two red apples to the left of a green bottle"


class SeedDetector:
    """The image colour encodes the seed; only seed 43 shows a correct scene."""

    def detect(self, image, names):
        seed = image.getpixel((0, 0))[2]
        found = [Detection("apple", (10, 10, 40, 40), 0.9), Detection("bottle", (150, 10, 190, 80), 0.9)]
        if seed == 43:
            found.append(Detection("apple", (50, 10, 80, 40), 0.9))
        return [d for d in found if d.label in names]


def fake_generate(prompt, seed):
    image = Image.new("RGB", (200, 100), (0, 0, seed))
    image.paste((220, 30, 30), (10, 10, 90, 45))
    image.paste((30, 180, 40), (150, 10, 190, 80))
    return image, 1.0


def evaluator():
    return ImageEvaluator(detector=SeedDetector(), use_clip=False)


def run(variant):
    return run_variant(variant, PROMPT, parse_prompt(PROMPT), fake_generate, evaluator())


def test_single_generation_variants():
    assert len(run("A").candidates) == len(run("B").candidates) == 1


def test_current_workflow_keeps_three_candidates_even_after_a_pass(monkeypatch):
    # Isolate orchestration. This seed-encoded fixture deliberately demonstrates
    # seed-driven improvement and is not evidence that Qwen improved an image.
    def planner(original, scene, report, history, validator, progress=None, **kwargs):
        text = [PROMPT, "A green bottle right of two red apples.",
                "Red apples: two, left of one green bottle."][len(history)]
        return CorrectionPlan(text, applied=[{"kind": "scene_graph"}],
            audit={"executed_method": "transformer", "validated_prompt": text})
    monkeypatch.setattr("modules.feedback.transformer.transformer_plan", planner)
    result = run_variant("D", PROMPT, parse_prompt(PROMPT), fake_generate, evaluator(),
                         prompt_validator=lambda text: [], full_workflow=True)
    assert len(result.candidates) == 3 and result.best.attempt == 2
    assert [c.seed for c in result.candidates] == [42, 43, 44]


def test_selection_variant_never_rewrites():
    assert len({c.prompt for c in run("C").candidates}) == 1


def test_budget_is_three():
    class Nothing:
        def detect(self, image, names):
            return []
    result = run_variant("D", PROMPT, parse_prompt(PROMPT), fake_generate,
                         ImageEvaluator(detector=Nothing(), use_clip=False), full_workflow=True)
    assert [c.seed for c in result.candidates] == [42, 43, 44]


def test_correction_without_failures_keeps_prompt():
    assert build_correction("x", parse_prompt(PROMPT), []) == "x"


def test_evaluation_end_to_end(tmp_path):
    args = ["--split", "dev", "--out", str(tmp_path), "--limit", "8"]
    run_ablation.main(args, generate=fake_generate, evaluator=evaluator())
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    # Existing offline evaluator has three historical variants; GUI has one workflow.
    assert len(lines) == 8 * 3
    run_ablation.main(args, generate=fake_generate, evaluator=evaluator())     # resume adds nothing
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == len(lines)

    make_review.main(tmp_path)
    sheet = tmp_path / "review" / "review.csv"
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert not any("variant" in name for name in rows[0])                      # blind
    for row in rows:
        row["answer"] = {"count": "1", "quality": "3"}.get(row["type"], "yes")
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    text = summarize.summarize(tmp_path)
    assert "| C |" in text and "C minus B" in text and "Count MAE" in text
    assert json.loads((tmp_path / "config.json").read_text())["split"] == "dev"
