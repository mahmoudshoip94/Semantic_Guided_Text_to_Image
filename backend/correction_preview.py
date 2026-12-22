"""Manual Qwen preview from saved evidence. Never generates or evaluates an image."""
from copy import deepcopy

from modules.CV.output import Check
from modules.NLP.output import require_generation_ready
from modules.feedback.transformer import transformer_plan
from .model import load_tokenizer
from .prompt_limits import check_prompt_limits
from .runtime import runtime_info


def validate_preview_prompt(text):
    """Validate using the cached FLUX tokenizer without loading model weights."""
    return check_prompt_limits(load_tokenizer(local_files_only=True), text)


class SavedVerificationEvidence:
    """Read-only adapter for actual exported CV evidence; does not recompute scores."""
    def __init__(self, data, scene):
        self._data = deepcopy(data)
        ids = {o["id"] for o in scene["objects"]}
        self.checks = []
        if not isinstance(data.get("checks"), list) or not data["checks"]:
            raise ValueError("Saved verification checks are required")
        for item in data["checks"]:
            if item.get("kind") not in {"presence", "count", "color", "relation"} or item.get("status") not in {"pass", "fail", "unknown"}:
                raise ValueError("Invalid saved constraint kind/status")
            object_ids = item.get("object_ids")
            if not isinstance(object_ids, list) or not object_ids or any(type(i) is not int or i not in ids for i in object_ids):
                raise ValueError("Saved constraint IDs do not belong to the original graph")
            if not isinstance(item.get("requirement"), str) or not isinstance(item.get("observed"), str):
                raise ValueError("Saved requirement and observed evidence must be text")
            self.checks.append(Check(item["kind"], item["requirement"], item["observed"], item["status"],
                                     list(object_ids), list(item.get("detection_ids", []))))

    def failed_checks(self):
        return [c for c in self.checks if c.status == "fail"]

    def to_dict(self):
        return deepcopy(self._data)


def preview_correction(original_prompt, scene, verification_report, history=None,
                       source_attempt=None, progress=None):
    original = deepcopy(scene)
    require_generation_ready(original, original_prompt)
    evidence = SavedVerificationEvidence(verification_report, original)
    if not evidence.failed_checks():
        raise ValueError("This saved attempt has no confirmed FAIL constraints; Qwen is not needed")
    history = deepcopy(history or [{"prompt": original_prompt, "correction": {}, "comparison": {}}])
    if any(not isinstance(h, dict) or not isinstance(h.get("prompt"), str) for h in history):
        raise ValueError("Invalid saved correction history")
    plan = transformer_plan(original_prompt, original, evidence, history,
        validate_preview_prompt, progress)
    return {"kind": "correction_preview", "preview_only": True, "image_generated": False,
            "source_attempt": source_attempt, "original_prompt": original_prompt, "scene": original,
            "saved_verification_report": deepcopy(verification_report), "history": history,
            "corrected_prompt": plan.prompt, "targets": plan.applied, "audit": plan.audit,
            "accepted_for_generation": bool(plan.applied), "notes": plan.skipped,
            "token_counts": plan.token_counts, "decision": plan.reason, "backend": runtime_info()}
