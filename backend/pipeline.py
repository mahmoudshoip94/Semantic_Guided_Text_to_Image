"""Connects NLP -> SDXL -> CV -> feedback for the web app."""
from __future__ import annotations

import os
import threading
import uuid
import time

from PIL import Image

from modules.CV.evaluator import ImageEvaluator, annotate
from modules.feedback.loop import SELECTION_POLICY, run_variant
from modules.NLP.qwen import understand_prompt
from modules.NLP.output import require_generation_ready
from modules.feedback.qwen_config import model_status as correction_model_status

from .generator import OUTPUT_DIR, generate_image, validate_prompt
from .runtime import runtime_info

# One request at a time: the models are shared and GPU memory is limited.
_lock = threading.Lock()
_evaluator = None


class _Evaluator:
    """Cache CV weights in RAM; each CV operation offloads its weights on exit."""

    def __init__(self):
        self.engine = ImageEvaluator()
        self.progress = None

    def evaluate(self, image, scene, prompt):
        return self.engine.evaluate(image, scene, prompt, progress=self.progress)


def generate_and_verify(prompt: str, negative_prompt=None, num_inference_steps=30,
                        guidance_scale=7.5, seed=42, width=1024, height=1024, progress=None,
                        correction_method="transformer", evaluation_mode=None, verify=True) -> dict:
    global _evaluator
    started = time.perf_counter()
    # The application always uses Qwen and the complete three-image feedback loop.
    correction_method = "transformer"
    evaluation_mode = None
    if progress:
        progress({"stage": "parsing", "message": "Understanding and validating scene requirements with Qwen"})
    scene = understand_prompt(prompt, progress)
    require_generation_ready(scene, prompt)
    if progress:
        progress({"stage": "waiting_gpu", "message": "Scene validated; waiting for the shared pipeline",
                  "scene": scene, "original_prompt": prompt})
    files: list[str] = []
    metadata: list[dict] = []

    def generate(text, current_seed):
        info = generate_image(prompt=text, negative_prompt=negative_prompt,
                              num_inference_steps=num_inference_steps,
                              guidance_scale=guidance_scale, seed=current_seed,
                              width=width, height=height, progress=progress)
        files.append(info["filename"])
        metadata.append(info)
        info["actual_generation_prompt"] = text
        if progress:
            progress({"stage": "image_saved", "message": "Candidate saved; preparing visual verification",
                      "image_url": f"/outputs/{info['filename']}", "image_attempt": len(files),
                      "actual_generation_prompt": text, "image_seed": current_seed})
        with Image.open(os.path.join(OUTPUT_DIR, info["filename"])) as image:
            return image.convert("RGB"), info["elapsed_seconds"]

    with _lock:
        if verify and _evaluator is None:
            _evaluator = _Evaluator()
        if verify:
            _evaluator.progress = progress
        try:
            result = run_variant("D", prompt, scene, generate, _evaluator, seed=seed, progress=progress,
                                 prompt_validator=lambda text: validate_prompt(text, negative_prompt),
                                 correction_method=correction_method, evaluation_mode=evaluation_mode,
                                 verify=verify, full_workflow=True)
        finally:
            if verify:
                _evaluator.progress = None

    attempts = []
    for filename, info, c in zip(files, metadata, result.candidates):
        boxes = f"boxes_{uuid.uuid4().hex[:8]}.png"
        boxes_url = f"/outputs/{boxes}"
        overlay_available = c.verified
        try:
            if c.verified:
                annotate(c.image, c.report.detections).save(os.path.join(OUTPUT_DIR, boxes))
            else:
                boxes_url = f"/outputs/{filename}"
        except Exception as exc:
            boxes_url = f"/outputs/{filename}"
            overlay_available = False
            result.errors.append(f"Attempt {c.attempt} overlay unavailable: {exc}")
        attempts.append({
            "attempt": c.attempt, "seed": c.seed, "prompt": c.prompt,
            "original_prompt": prompt, "actual_generation_prompt": info["actual_generation_prompt"],
            "optimized_prompt": c.correction.get("validated_prompt") if c.correction.get("executed_method") == "transformer" else None,
            "executed_method": c.correction.get("executed_method"),
            "previous_prompt": result.candidates[c.attempt - 2].prompt if c.attempt > 1 else prompt,
            "image_url": f"/outputs/{filename}", "boxes_url": boxes_url,
            "seconds": c.seconds, "report": c.report.to_dict(),
            "metadata": info, "overlay_available": overlay_available,
            "verified": c.verified, "error": c.error,
            "corrections": c.corrections, "correction_notes": c.correction_notes,
            "token_counts": c.token_counts, "comparison": c.comparison,
            "selection_reason": c.selection_reason, "best_after_attempt": c.best_after_attempt,
            "correction_source_attempt": c.correction_source_attempt,
            "correction": c.correction,
        })
    return {
        "original_prompt": prompt,
        "evaluation_mode": evaluation_mode, "verification_enabled": verify, "base_seed": seed,
        "seeds": [c.seed for c in result.candidates],
        "optimized_prompt": result.correction_events[0].get("validated_prompt") if result.correction_events and
                            result.correction_events[0].get("purpose") == "initial_optimization" and
                            result.correction_events[0].get("executed_method") == "transformer" else None,
        "scene": scene,
        "attempts": attempts,
        "best_attempt": result.best.attempt,
        "errors": result.errors,
        "partial": bool(result.errors),
        "width": width, "height": height,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "correction_method": correction_method, "correction_events": result.correction_events,
        "requested_correction_method": correction_method,
        "accepted_correction_method": correction_method,
        "executed_correction_methods": sorted({c.correction.get("executed_method", "none")
                                               for c in result.candidates}),
        "backend": runtime_info(),
        "correction_model": correction_model_status(),
        "generation_config": {"negative_prompt": negative_prompt, "steps": num_inference_steps,
                              "guidance_scale": guidance_scale, "initial_seed": seed,
                              "base_seed": seed, "seed_policy": "base_seed + attempt - 1",
                              "evaluation_mode": evaluation_mode,
                              "width": width, "height": height,
                              "correction_method": correction_method,
                              "scheduler": metadata[0].get("scheduler") if metadata else None,
                              "model_id": metadata[0]["model_id"] if metadata else None},
        "cv_models": {"detector": {"model_id": _evaluator.engine.detector.model_id,
                                    "device": _evaluator.engine.detector.device},
                      "similarity": {"model_id": getattr(_evaluator.engine.similarity, "model_id", None),
                                     "device": getattr(_evaluator.engine.similarity, "device", None)}} if verify else {},
        "stop_reason": result.stop_reason,
        "selection_policy": SELECTION_POLICY,
        "best_selection_reason": ("CV verification disabled; no semantic score measured" if not verify else
                                  f"Attempt {result.best.attempt} retained after reviewing {len(result.candidates)} candidates. "
                                  f"Supported semantic adherence: {result.best.report.score:.1%}; "
                                  f"{result.best.report.passed} passed, {result.best.report.failed} failed, "
                                  f"{result.best.report.unknown} unknown. " + SELECTION_POLICY),
    }
