"""Offline legacy comparison with fixed settings and sequential feedback seeds.

    python -m evaluation.run_ablation --split dev  --out results/dev
    python -m evaluation.run_ablation --split test --out results/test

It can be stopped and started again: finished images and results are reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from modules.feedback.loop import EVALUATION_VARIANTS, run_variant
from modules.NLP.parser import parse_prompt

PROMPTS = Path(__file__).with_name("prompts.json")


def _key(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


class CachedGenerator:
    """Same (prompt, seed) = same image for every variant, generated only once."""

    def __init__(self, generate, folder: Path):
        self.generate, self.folder = generate, folder
        folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, prompt, seed):
        name = _key(prompt, seed)
        png, meta = self.folder / f"{name}.png", self.folder / f"{name}.json"
        if not (png.exists() and meta.exists()):
            image, seconds = self.generate(prompt, seed)
            image.save(png)
            meta.write_text(json.dumps({"prompt": prompt, "seed": seed, "seconds": seconds}))
        with Image.open(png) as stored:
            image = stored.convert("RGB")
        image.info["file"] = png.name
        return image, json.loads(meta.read_text())["seconds"]


class TimedEvaluator:
    def __init__(self, evaluator):
        self.evaluator, self.seconds = evaluator, {}

    def evaluate(self, image, scene, prompt):
        start = time.time()
        report = self.evaluator.evaluate(image, scene, prompt)
        self.seconds[image.info.get("file")] = time.time() - start
        return report


def flux_generator(steps, guidance, size):
    from backend.generator import OUTPUT_DIR, generate_image

    def generate(prompt, seed):
        info = generate_image(prompt, steps, guidance, seed, size, size)
        path = Path(OUTPUT_DIR) / info["filename"]
        with Image.open(path) as stored:
            image = stored.convert("RGB")
        path.unlink()                       # the cache keeps its own copy
        return image, info["elapsed_seconds"]
    return generate


def web_evaluator():
    from backend.pipeline import _Evaluator
    return _Evaluator()


def main(argv=None, generate=None, evaluator=None, prompt_validator=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=list(EVALUATION_VARIANTS), choices=list(EVALUATION_VARIANTS))
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, choices=[1.0], default=1.0)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="only the first N prompts (quick pilot)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in ("split", "steps", "guidance", "size", "seed")}
    config["evaluation_protocol"] = "sequential-seed-flux-nf4-v1"
    if generate is None:
        from backend.model import MODEL_ID, REVISION
        config.update(model_id=MODEL_ID, model_revision=REVISION, quantization="NF4")
    config_file = out / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise SystemExit(f"{out} was created with other settings; use a new --out folder")
    config_file.write_text(json.dumps(config))

    rows = [r for r in json.loads(PROMPTS.read_text(encoding="utf-8")) if r["split"] == args.split]
    rows = rows[: args.limit]
    results_file = out / "results.jsonl"
    done = set()
    if results_file.exists():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            done.add((item["id"], item["variant"]))

    cached = CachedGenerator(generate or flux_generator(args.steps, args.guidance, args.size), out / "images")
    timed = TimedEvaluator(evaluator or web_evaluator())
    if generate is None and prompt_validator is None:
        from backend.generator import validate_prompt
        prompt_validator = validate_prompt

    for n, row in enumerate(rows, 1):
        scene = parse_prompt(row["prompt"])
        for variant in args.variants:
            if (row["id"], variant) in done:
                continue
            mode = EVALUATION_VARIANTS[variant]
            result = run_variant("D", row["prompt"], scene, cached, timed, seed=args.seed,
                                 prompt_validator=prompt_validator, evaluation_mode=mode)
            best = result.best
            latency = sum(c.seconds for c in result.candidates)
            latency += sum(timed.seconds[c.image.info["file"]] for c in result.candidates)
            latency += sum(event.get("seconds") or 0 for event in result.correction_events)
            names = [o["name"] for o in scene["objects"]]
            record = {
                "id": row["id"], "variant": variant, "image": best.image.info["file"],
                "evaluation_mode": mode, "base_seed": args.seed,
                "seeds": [c.seed for c in result.candidates],
                "original_prompt": row["prompt"], "correction_events": result.correction_events,
                "attempts": [{"attempt": c.attempt, "seed": c.seed, "actual_generation_prompt": c.prompt,
                              "correction": c.correction, "report": c.report.to_dict()} for c in result.candidates],
                "prompt_used": best.prompt, "generations": len(result.candidates),
                "seconds": round(latency, 2), "verifier": best.report.to_dict(),
                "verifier_counts": {name: sum(d.label == name and d.score >= 0.35
                                              for d in best.report.detections) for name in names},
            }
            with results_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"[{n}/{len(rows)}] {variant:>2} {row['prompt']!r}: "
                  f"{best.report.passed}/{len(best.report.checks)} passed, "
                  f"{len(result.candidates)} generation(s)")


if __name__ == "__main__":
    main()
