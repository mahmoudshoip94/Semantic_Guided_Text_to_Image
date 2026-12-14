"""Connects NLP -> SDXL -> CV -> feedback for the web app."""
from __future__ import annotations

import os
import threading
import uuid

from PIL import Image

from modules.CV.evaluator import ImageEvaluator, annotate
from modules.feedback.loop import run_variant
from modules.NLP.parser import parse_prompt

from .generator import OUTPUT_DIR, generate_image

# One request at a time: the models are shared and GPU memory is limited.
_lock = threading.Lock()
_evaluator = None
# Set CV_KEEP_LOADED=1 on a large GPU to avoid reloading the CV models every time.
_KEEP_LOADED = os.getenv("CV_KEEP_LOADED") == "1"


class _Evaluator:
    """Runs the CV engine, then frees the GPU so SDXL can generate again."""

    def __init__(self):
        self.engine = ImageEvaluator()

    def evaluate(self, image, scene, prompt):
        try:
            return self.engine.evaluate(image, scene, prompt)
        finally:
            if not _KEEP_LOADED:
                self.engine.unload()


def generate_and_verify(prompt: str, negative_prompt=None, num_inference_steps=30,
                        guidance_scale=7.5, seed=42) -> dict:
    global _evaluator
    scene = parse_prompt(prompt)
    files: list[str] = []

    def generate(text, current_seed):
        info = generate_image(prompt=text, negative_prompt=negative_prompt,
                              num_inference_steps=num_inference_steps,
                              guidance_scale=guidance_scale, seed=current_seed)
        files.append(info["filename"])
        with Image.open(os.path.join(OUTPUT_DIR, info["filename"])) as image:
            return image.convert("RGB"), info["elapsed_seconds"]

    with _lock:
        if _evaluator is None:
            _evaluator = _Evaluator()
        result = run_variant("D", prompt, scene, generate, _evaluator, seed=seed)

    attempts = []
    for filename, c in zip(files, result.candidates):
        boxes = f"boxes_{uuid.uuid4().hex[:8]}.png"
        annotate(c.image, c.report.detections).save(os.path.join(OUTPUT_DIR, boxes))
        attempts.append({
            "attempt": c.attempt, "seed": c.seed, "prompt": c.prompt,
            "image_url": f"/outputs/{filename}", "boxes_url": f"/outputs/{boxes}",
            "seconds": c.seconds, "report": c.report.to_dict(),
        })
    return {
        "original_prompt": prompt,
        "scene": scene,
        "attempts": attempts,
        "best_attempt": result.best.attempt,
    }
