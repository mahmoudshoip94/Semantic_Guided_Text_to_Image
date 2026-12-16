"""Manual Qwen preview from saved evidence. Never generates or evaluates an image."""
from copy import deepcopy
import threading

from modules.CV.output import Check
from modules.NLP.output import require_generation_ready
from modules.feedback.transformer import transformer_plan
from .model import MODEL_ID
from .prompt_limits import PromptLimitError
from .runtime import runtime_info

_tokenizers = None
_tokenizer_lock = threading.Lock()


def validate_preview_prompt(text, negative_prompt=None):
    """Read cached native SDXL tokenizer/config files only, without loading SDXL weights."""
    global _tokenizers
    with _tokenizer_lock:
        if _tokenizers is None:
            from transformers import CLIPTokenizer, CLIPTextConfig
            pairs = []
            for suffix in ("", "_2"):
                tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer" + suffix,
                                                          local_files_only=True)
                config = CLIPTextConfig.from_pretrained(MODEL_ID, subfolder="text_encoder" + suffix,
                                                       local_files_only=True)
                pairs.append(("text_encoder" + suffix, tokenizer,
                              min(tokenizer.model_max_length, config.max_position_embeddings)))
            _tokenizers = pairs
        counts = []
        for name, tokenizer, limit in _tokenizers:
            for field, value in (("prompt", text), ("negative_prompt", negative_prompt)):
                if value and value.strip():
                    ids = tokenizer(value, truncation=False, add_special_tokens=True)["input_ids"]
                    counts.append({"field": field, "encoder": name, "tokens": len(ids), "limit": limit})
        if any(c["tokens"] > c["limit"] for c in counts):
            raise PromptLimitError(counts)
        return counts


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


def preview_correction(original_prompt, scene, verification_report, history=None, negative_prompt=None,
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
        lambda text: validate_preview_prompt(text, negative_prompt), progress)
    return {"kind": "correction_preview", "preview_only": True, "image_generated": False,
            "source_attempt": source_attempt, "original_prompt": original_prompt, "scene": original,
            "saved_verification_report": deepcopy(verification_report), "history": history,
            "negative_prompt": negative_prompt,
            "corrected_prompt": plan.prompt, "targets": plan.applied, "audit": plan.audit,
            "accepted_for_generation": bool(plan.applied), "notes": plan.skipped,
            "token_counts": plan.token_counts, "decision": plan.reason, "backend": runtime_info()}
