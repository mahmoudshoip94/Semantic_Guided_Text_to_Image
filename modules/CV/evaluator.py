"""evaluator.py - public entry point of the CV evaluation engine.

Question it answers: does the generated image really show the scene the user asked for?
Input : the image + the NLP scene graph (modules/NLP/output.py contract).
Output: EvaluationReport (modules/CV/output.py) with one pass/fail/unknown check per
        supported requirement, a score, and a CLIP prompt-image similarity.

Checks (Team Computer Vision - Image Evaluation):
    1. object detection      -> presence + count of every requested object
    2. attribute verification -> colour of the matched instances
    3. relationship evaluation -> left_of / right_of / above / below from boxes
    4. semantic similarity    -> CLIP score between prompt and image
Requirements the MVP cannot check (size, material, next_to, context...) are listed
as "unverified" instead of being guessed.

Usage (from the project root):
    from modules.CV.evaluator import ImageEvaluator
    report = ImageEvaluator().evaluate(image, scene_graph_dict, prompt)
    report.to_dict()

CLI:
    python -m modules.CV.evaluator outputs/img.png --prompt "two red apples left of a green bottle"
    python -m modules.CV.evaluator outputs/img.png --scene scene.json
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from PIL import Image, ImageDraw

from .color import COLOR_SYNONYMS, check_color
from .detector import CONFIDENT_THRESHOLD, BaseDetector, GroundingDinoDetector
from .output import (
    COLOR, COUNT, FAIL, PASS, PRESENCE, RELATION, UNKNOWN,
    Check, Detection, EvaluationReport,
)
from .relations import VERIFIABLE, check_relation


def requested_color(obj: dict) -> Optional[str]:
    """The colour to verify: NLP 'color' field, else the single colour attribute."""
    if obj.get("color"):
        return obj["color"]
    colors = [a for a in obj.get("attributes", []) if a.lower() in COLOR_SYNONYMS]
    return colors[0] if len(colors) == 1 else None


def _plural(n: int, name: str) -> str:
    return f"{n} {name}" if n == 1 else f"{n} x {name}"


class ImageEvaluator:
    def __init__(
        self,
        detector: Optional[BaseDetector] = None,
        similarity=None,
        use_clip: bool = True,
        confident_threshold: float = CONFIDENT_THRESHOLD,
    ):
        self.detector = detector if detector is not None else GroundingDinoDetector()
        if similarity is None and use_clip:
            from .similarity import ClipSimilarity
            similarity = ClipSimilarity()
        self.similarity = similarity
        self.confident_threshold = confident_threshold

    def unload(self) -> None:
        """Give the GPU back to SDXL between candidates."""
        for part in (self.detector, self.similarity):
            if hasattr(part, "unload"):
                part.unload()

    # ------------------------------------------------------------------
    def evaluate(self, image: Image.Image, scene: dict, prompt: Optional[str] = None) -> EvaluationReport:
        image = image.convert("RGB")
        objects = scene.get("objects", [])
        report = EvaluationReport()

        names = list(dict.fromkeys(o["name"] for o in objects))
        detections = self.detector.detect(image, names)
        report.detections = detections
        confident = {n: [d for d in detections if d.label == n and d.score >= self.confident_threshold] for n in names}
        weak = {n: [d for d in detections if d.label == n and d.score < self.confident_threshold] for n in names}

        # 1. presence + count (objects that share a name share one pool of instances)
        for name in names:
            group = [o for o in objects if o["name"] == name]
            ids = [o["id"] for o in group]
            c, w = len(confident[name]), len(weak[name])
            report.checks.append(self._presence(name, ids, c, w))
            counts = [o.get("count") for o in group]
            if all(isinstance(n, int) for n in counts):
                report.checks.append(self._count(name, ids, sum(counts), c, w))
            else:
                report.unverified.append(f"count of '{name}' (not a precise number)")

        # 2. colour + other attributes; also decide which instances belong to which object
        instances: dict[int, list[Detection]] = {}
        for obj in objects:
            pool = confident[obj["name"]]
            instances[obj["id"]] = pool
            color = requested_color(obj)
            for attr in obj.get("attributes", []):
                if attr != color:
                    report.unverified.append(f"{obj['name']}: {attr}")
            if color is None:
                continue
            check, matched = self._color(image, obj, color, pool)
            report.checks.append(check)
            instances[obj["id"]] = matched

        # 3. relations
        for rel in scene.get("relationships", []):
            text = f"{rel['subject']} {rel['relation']} {rel['object']}"
            if not rel.get("verifiable", rel.get("type") in VERIFIABLE):
                report.unverified.append(text)
                continue
            subj, obj = instances.get(rel["subject_id"], []), instances.get(rel["object_id"], [])
            status, observed = check_relation(rel["type"], subj, obj, image.size)
            # Proposal §07: a missing instance prevents a full pass on a group relation.
            by_id = {o["id"]: o for o in objects}
            missing = any(
                len(found) < (by_id.get(i, {}).get("count") or 1)
                for found, i in ((subj, rel["subject_id"]), (obj, rel["object_id"]))
            )
            if status == PASS and missing:
                status, observed = UNKNOWN, observed + ", but an instance is missing"
            report.checks.append(Check(RELATION, text, observed, status,
                                       [rel["subject_id"], rel["object_id"]]))

        report.unverified.extend(scene.get("context", []))

        # 4. semantic similarity
        text = prompt or scene.get("refined_prompt")
        if self.similarity is not None and text:
            report.clip_score = self.similarity.score(image, text)

        if not objects:
            report.warnings.append("scene graph has no objects: nothing to verify")
        return report

    # ------------------------------------------------------------------
    @staticmethod
    def _presence(name: str, ids: list[int], c: int, w: int) -> Check:
        if c:
            status, observed = PASS, f"{_plural(c, name)} detected"
        elif w:
            status, observed = UNKNOWN, f"only low-confidence {name} detections ({w})"
        else:
            status, observed = FAIL, f"no {name} detected"
        return Check(PRESENCE, f"{name} present", observed, status, ids)

    @staticmethod
    def _count(name: str, ids: list[int], need: int, c: int, w: int) -> Check:
        if c == need:
            status = PASS
        elif c < need <= c + w:
            status = UNKNOWN                   # weak detections could make up the difference
        else:
            status = FAIL
        observed = f"{c} confident" + (f" + {w} weak" if w else "")
        return Check(COUNT, f"{name} count = {need}", observed, status, ids)

    @staticmethod
    def _color(image, obj: dict, color: str, pool: list[Detection]) -> tuple[Check, list[Detection]]:
        name, need = obj["name"], obj.get("count") or 1
        requirement = f"{name} is {color}"
        if not pool:
            return Check(COLOR, requirement, f"no confident {name} to inspect", UNKNOWN, [obj["id"]]), []

        results = [(d, check_color(image, d.box, color)) for d in pool]
        passed = [d for d, r in results if r.status == PASS]
        unsure = [d for d, r in results if r.status == UNKNOWN]
        # Colour is judged on the instances that exist; a missing instance is the count check's job.
        need = min(need, len(pool))
        if len(passed) >= need:
            status = PASS
        elif len(passed) + len(unsure) < need:
            status = FAIL
        else:
            status = UNKNOWN
        observed = f"{len(passed)}/{len(pool)} look {color}"
        worst = next((r for _, r in results if r.status != PASS), None)
        if worst is not None:
            observed += f"; other: {worst.describe()}"
        # Instances used for this object's relations: the ones that match its colour.
        matched = passed or unsure or pool
        return Check(COLOR, requirement, observed, status, [obj["id"]]), matched


# ==========================================================================
# Helpers for the UI / debugging
# ==========================================================================
def annotate(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Copy of the image with the detection boxes drawn on it."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for d in detections:
        color = "lime" if d.score >= CONFIDENT_THRESHOLD else "orange"
        draw.rectangle(d.box, outline=color, width=3)
        draw.text((d.box[0] + 4, d.box[1] + 4), f"{d.label} {d.score:.2f}", fill=color)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check a generated image against a scene graph.")
    ap.add_argument("image")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="prompt text; parsed with the NLP engine")
    src.add_argument("--scene", help="path to a scene-graph JSON file")
    ap.add_argument("--no-clip", action="store_true", help="skip the CLIP similarity")
    ap.add_argument("--annotate", help="save an image with the detection boxes here")
    args = ap.parse_args(argv)

    if args.prompt:
        from modules.NLP.parser import SemanticParser
        scene = SemanticParser().parse(args.prompt)
    else:
        with open(args.scene, encoding="utf-8") as f:
            scene = json.load(f)

    image = Image.open(args.image)
    evaluator = ImageEvaluator(use_clip=not args.no_clip)
    report = evaluator.evaluate(image, scene, args.prompt)
    if args.annotate:
        annotate(image, report.detections).save(args.annotate)
    json.dump(report.to_dict(), sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
