"""detector.py - open-vocabulary object detection (pretrained, inference only).

Uses Grounding DINO tiny (proposal §06 B) through Hugging Face transformers:
we query the object names from the scene graph, keep boxes + confidence scores,
and remove duplicate boxes per class (class-aware NMS) so instances can be counted.

Hardware: ~0.7 GB of weights in fp32. Runs on a 4 GB GPU (inference only) or on CPU.
Call unload() after evaluating so SDXL gets the GPU back (sequential loading).
No training / fine-tuning happens here.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Protocol

from PIL import Image

from .output import Detection

MODEL_ID = os.getenv("CV_DETECTOR_ID", "IDEA-Research/grounding-dino-tiny")

# Anything under LOW_THRESHOLD is dropped. Between LOW and CONFIDENT a detection is
# "weak" evidence (can make a check unknown); at or above CONFIDENT it counts.
LOW_THRESHOLD = 0.25
CONFIDENT_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
NMS_IOU = 0.5
NESTED = 0.85           # a box >= 85% inside a better same-class box is a duplicate


class BaseDetector(Protocol):
    def detect(self, image: Image.Image, names: Iterable[str]) -> list[Detection]: ...


# ==========================================================================
# Box helpers (pure Python, also used by the tests)
# ==========================================================================
def iou(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def containment(a: tuple, b: tuple) -> float:
    """Share of the smaller box that lies inside the other one."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0


def nms(detections: list[Detection], iou_threshold: float = NMS_IOU,
        contain_threshold: float = NESTED) -> list[Detection]:
    """Class-aware non-maximum suppression: keep the best box of each overlapping group.
    A box almost fully inside a better box of the same class is a duplicate too
    (Grounding DINO often returns the whole object plus a part of it)."""
    kept: list[Detection] = []
    for d in sorted(detections, key=lambda d: -d.score):
        duplicate = any(
            k.label == d.label and (iou(k.box, d.box) >= iou_threshold
                                    or containment(k.box, d.box) >= contain_threshold)
            for k in kept
        )
        if not duplicate:
            kept.append(d)
    return kept


def match_phrase(phrase: str, names: list[str]) -> Optional[str]:
    """Map the detector's text label (e.g. 'dog', 'red car') back to one requested name."""
    words = set(phrase.lower().replace(".", " ").split())
    best, best_score = None, 0
    for name in names:
        n = name.lower()
        if n in phrase.lower():
            score = 2 + len(n)          # full name present; longer names win ties
        elif n.split()[-1] in words:
            score = 1                   # head noun present ("light" of "traffic light")
        else:
            continue
        if score > best_score:
            best, best_score = name, score
    return best


def build_query(names: Iterable[str]) -> str:
    """Grounding DINO wants lowercase phrases, each ending with a period: 'dog. car.'"""
    return " ".join(f"{n.lower().strip()}." for n in names)


# ==========================================================================
# Grounding DINO
# ==========================================================================
class GroundingDinoDetector:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: Optional[str] = None,
        low_threshold: float = LOW_THRESHOLD,
        text_threshold: float = TEXT_THRESHOLD,
    ):
        self.model_id = model_id
        self.device = device
        self.low_threshold = low_threshold
        self.text_threshold = text_threshold
        self._processor = None
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
        self._model.to(self.device).eval()

    def unload(self) -> None:
        """Free the GPU memory (call before generating the next SDXL candidate)."""
        self._model = None
        self._processor = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def detect(self, image: Image.Image, names: Iterable[str]) -> list[Detection]:
        import torch

        names = list(dict.fromkeys(n for n in names if n))      # unique, keep order
        if not names:
            return []
        self.load()
        image = image.convert("RGB")

        inputs = self._processor(images=image, text=build_query(names), return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        result = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.low_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],          # (height, width)
        )[0]
        # Newer transformers return strings in "text_labels"; older ones in "labels".
        phrases = result.get("text_labels", result.get("labels"))

        detections = []
        for box, score, phrase in zip(result["boxes"], result["scores"], phrases):
            label = match_phrase(str(phrase), names)
            if label is None:
                continue
            detections.append(Detection(
                label=label,
                box=tuple(float(v) for v in box.tolist()),
                score=float(score),
                phrase=str(phrase),
            ))
        return nms(detections)
