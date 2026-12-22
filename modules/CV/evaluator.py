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

from .color import COLOR_SYNONYMS, CROP_MARGIN, PASS_SHARE, FAIL_SHARE, FAIL_DOMINANT, check_color
from .assignment import assign_instances
from .detector import CONFIDENT_THRESHOLD, LOW_THRESHOLD, NMS_IOU, NESTED, BaseDetector, GroundingDinoDetector
from .output import (
    COLOR, COUNT, FAIL, PASS, PRESENCE, RELATION, UNKNOWN,
    Check, Detection, EvaluationReport,
)
from .relations import MARGIN, VERIFIABLE, check_relation
from modules.gpu import gpu_operation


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
        """Give the GPU back to FLUX.2 Klein between candidates."""
        for part in (self.detector, self.similarity):
            if hasattr(part, "unload"):
                part.unload()

    # ------------------------------------------------------------------
    @gpu_operation("CV verification")
    def evaluate(self, image: Image.Image, scene: dict, prompt: Optional[str] = None, progress=None) -> EvaluationReport:
        image = image.convert("RGB")
        objects = scene.get("objects", [])
        report = EvaluationReport()

        names = list(dict.fromkeys(o["name"] for o in objects))
        if progress:
            progress({"stage": "detecting", "message": "Grounding DINO: loading / detecting objects"})
        detections = self.detector.detect(image, names)
        if progress:
            progress({"stage": "verifying", "message": "Checking assignments, counts, colors and spatial relations"})
        for i, d in enumerate(detections, 1):
            if not d.id:
                d.id = f"d{i}"
        report.detections = detections
        report.raw_detections = list(getattr(self.detector, "last_detections", detections))
        report.warnings.extend(getattr(self.detector, "last_warnings", []))
        report.thresholds = {"confident": self.confident_threshold,
                             "low": getattr(self.detector, "low_threshold", LOW_THRESHOLD),
                             "duplicate_iou": NMS_IOU, "ambiguous_containment": NESTED,
                             "spatial_margin": MARGIN, "color_crop_margin": CROP_MARGIN,
                             "color_pass_share": PASS_SHARE, "color_pass_lead": 0.10,
                             "color_fail_share": FAIL_SHARE, "color_fail_dominance": FAIL_DOMINANT}
        confident = {n: [d for d in detections if d.label == n and
                        d.score >= self.confident_threshold and not d.uncertain] for n in names}
        weak = {n: [d for d in detections if (d.label == n and
                   (d.score < self.confident_threshold or d.uncertain)) or not d.label] for n in names}
        colors = {o["id"]: requested_color(o) for o in objects}
        evidence = {}
        for d in detections:
            for color in dict.fromkeys(colors[o["id"]] for o in objects
                                       if o["name"] == d.label and colors[o["id"]]):
                result = check_color(image, d.box, color)
                evidence[d.id, color] = result
                report.color_evidence.append({
                    "detection_id": d.id, "requested": color, "status": result.status,
                    "dominant": result.dominant, "requested_share": round(float(result.requested_share), 3),
                    "shares": {k: round(float(v), 3) for k, v in result.shares.items()},
                })
        usable = [d for pool in confident.values() for d in pool]
        instances, reasons = assign_instances(objects, usable, colors, evidence)
        complete = {}
        if any(d.uncertain for d in detections):
            report.warnings.append("Ambiguous/clipped boxes are shown but excluded from confident counts and assignment")

        # 1. presence + count (objects that share a name share one pool of instances)
        for name in names:
            group = [o for o in objects if o["name"] == name]
            ids = [o["id"] for o in group]
            c, w = len(confident[name]), len(weak[name])
            report.checks.append(self._presence(name, ids, c, w))
            report.checks[-1].detection_ids = [d.id for d in confident[name] + weak[name]]
            counts = [o.get("count") for o in group]
            if all(type(n) is int for n in counts):
                report.checks.append(self._count(name, ids, sum(counts), c, w))
                report.checks[-1].detection_ids = [d.id for d in confident[name] + weak[name]]
            else:
                report.unverified.append(f"count of '{name}' (not a precise number)")

        # 2. Object IDs receive disjoint sets; no fallback to another object's pool.
        for obj in objects:
            oid, name = obj["id"], obj["name"]
            pool, color = instances[oid], colors[oid]
            need = obj.get("count")
            complete[oid] = bool(pool) and (need is None or len(pool) == need) and not weak[name]
            report.assignments.append({
                "object_id": oid, "name": name, "requested_count": need, "requested_color": color,
                "detection_ids": [d.id for d in pool], "complete": complete[oid],
                "reason": reasons[oid],
            })
            same_class = [o for o in objects if o["name"] == name]
            if len(same_class) > 1:
                report.checks.append(Check(PRESENCE, f"{name} [object {oid}] present",
                                           reasons[oid], PASS if pool else UNKNOWN, [oid],
                                           [d.id for d in pool]))
                if need is not None:
                    report.checks.append(Check(COUNT, f"{name} [object {oid}] count = {need}",
                        f"{len(pool)} uniquely assigned; {reasons[oid]}",
                        PASS if complete[oid] else UNKNOWN, [oid], [d.id for d in pool]))
            for attr in obj.get("attributes", []):
                if attr != color:
                    report.unverified.append(f"{obj['name']}: {attr}")
            if color is None:
                continue
            results = [evidence[d.id, color] for d in pool]
            status = UNKNOWN
            if complete[oid] and any(r.status == FAIL for r in results):
                status = FAIL
            elif complete[oid] and all(r.status == PASS for r in results):
                status = PASS
            observed = "; ".join(f"{d.id}: {r.status}, {r.describe()}" for d, r in zip(pool, results))
            if not complete[oid]:
                observed += "; incomplete or uncertain instance evidence"
            report.checks.append(Check(COLOR, f"{name} is {color}",
                                       observed.lstrip('; ') or reasons[oid], status, [oid],
                                       [d.id for d in pool]))

        # 3. relations
        for rel in scene.get("relationships", []):
            text = f"{rel['subject']} {rel['relation']} {rel['object']}"
            if rel.get("type") not in VERIFIABLE or not rel.get("verifiable", True):
                report.unverified.append(text)
                continue
            subj, obj = instances.get(rel["subject_id"], []), instances.get(rel["object_id"], [])
            status, observed = check_relation(rel["type"], subj, obj, image.size)
            ids = [rel["subject_id"], rel["object_id"]]
            identity_uncertain = any(not complete.get(oid, False) or
                (colors.get(oid) and any(evidence[d.id, colors[oid]].status != PASS
                                        for d in instances.get(oid, []))) for oid in ids)
            if identity_uncertain:
                status, observed = UNKNOWN, observed + "; incomplete or ambiguous endpoint identity/color"
            report.checks.append(Check(RELATION, text, observed, status,
                                       ids, [d.id for d in subj + obj]))

        report.unverified.extend(scene.get("context", []))
        report.unverified.extend(scene.get("unverified_requirements", []))
        report.unverified = list(dict.fromkeys(report.unverified))

        # 4. semantic similarity
        text = prompt or scene.get("refined_prompt")
        if self.similarity is not None and text:
            if progress:
                progress({"stage": "clip", "message": "CLIP: measuring prompt-image similarity"})
            try:
                report.clip_score = self.similarity.score(image, text)
            except Exception as exc:
                # CLIP is only a tie-break; retain completed predicate checks.
                report.warnings.append(f"CLIP unavailable; visual checks retained: {exc}")

        if not objects:
            report.warnings.append("scene graph has no objects: nothing to verify")
        return report

    # ------------------------------------------------------------------
    @staticmethod
    def _presence(name: str, ids: list[int], c: int, w: int) -> Check:
        if c:
            status, observed = PASS, f"{_plural(c, name)} detected"
        elif w:
            status, observed = UNKNOWN, f"only weak or ambiguous {name} detections ({w})"
        else:
            status, observed = UNKNOWN, f"no {name} detected; absence is not established"
        return Check(PRESENCE, f"{name} present", observed, status, ids)

    @staticmethod
    def _count(name: str, ids: list[int], need: int, c: int, w: int) -> Check:
        if c > need:
            status = FAIL
        elif not c or w:
            status = UNKNOWN
        elif c == need and not w:
            status = PASS
        else:
            status = FAIL  # confident nonzero count mismatch without ambiguous evidence
        observed = f"{c} confident" + (f" + {w} weak" if w else "")
        return Check(COUNT, f"{name} count = {need}", observed, status, ids)

# ==========================================================================
# Helpers for the UI / debugging
# ==========================================================================
def annotate(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Copy of the image with the detection boxes drawn on it."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for d in detections:
        color = "lime" if d.score >= CONFIDENT_THRESHOLD and not d.uncertain else "orange"
        draw.rectangle(d.box, outline=color, width=3)
        draw.text((d.box[0] + 4, d.box[1] + 4), f"{d.id} {d.label or '?'} {d.score:.2f}", fill=color)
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
