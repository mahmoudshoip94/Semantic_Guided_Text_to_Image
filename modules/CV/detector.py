"""detector.py - open-vocabulary object detection (pretrained, inference only).

Uses Grounding DINO tiny (proposal §06 B) through Hugging Face transformers:
we query the object names from the scene graph, keep boxes + confidence scores,
and remove duplicate boxes per class (class-aware NMS) so instances can be counted.

Hardware: ~0.7 GB of weights in fp32. Runs on a 4 GB GPU (inference only) or on CPU.
Call unload() after evaluating so FLUX.2 Klein gets the GPU back (sequential loading).
No training / fine-tuning happens here.
"""
from __future__ import annotations

import os
import math
import re
from typing import Iterable, Optional, Protocol

from PIL import Image

from .output import Detection
from modules.gpu import gpu_operation

MODEL_ID = os.getenv("CV_DETECTOR_ID", "IDEA-Research/grounding-dino-tiny")

# Anything under LOW_THRESHOLD is dropped. Between LOW and CONFIDENT a detection is
# "weak" evidence (can make a check unknown); at or above CONFIDENT it counts.
LOW_THRESHOLD = 0.25
CONFIDENT_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
NMS_IOU = 0.90          # suppress only near-identical same-class boxes
NESTED = 0.85           # containment alone is ambiguous, never enough to suppress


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
    """Suppress near-identical boxes; retain uncertain overlaps for inspection.

    Nested boxes may be distinct occluded objects. They must not silently become
    either one confident instance or two confident instances.
    """
    kept: list[Detection] = []
    for index, d in enumerate(detections, 1):
        if not d.id:
            d.id = f"d{index}"
    for d in sorted(detections, key=lambda d: -d.score):
        duplicate = next((k for k in kept if k.label == d.label
                          and iou(k.box, d.box) >= iou_threshold), None)
        if duplicate is not None:
            d.suppressed_by = duplicate.id
            d.notes.append("near-identical same-class box suppressed")
            continue
        kept.append(d)
    for i, d in enumerate(kept):
        for other in kept[i + 1:]:
            overlap = iou(d.box, other.box)
            ambiguous = (d.label == other.label and
                         (overlap >= 0.5 or containment(d.box, other.box) >= contain_threshold))
            # A near-identical physical region with two class labels is not two instances.
            ambiguous |= d.label != other.label and overlap >= 0.85
            if ambiguous:
                for a, b in ((d, other), (other, d)):
                    a.uncertain = True
                    a.notes.append(f"ambiguous overlap with {b.id}")
    return kept


def match_phrase(phrase: str, names: list[str]) -> Optional[str]:
    """Map the detector's text label (e.g. 'dog', 'red car') back to one requested name."""
    tokens = re.findall(r"\w+", phrase.lower())
    text = " " + " ".join(tokens) + " "
    matches = [name for name in names if " " + name.lower() + " " in text]
    # Prefer a compound over its own head noun, but reject multi-class phrases.
    matches = [n for n in matches if not any(n != m and n.lower() in m.lower().split()
                                            for m in matches)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        return None
    heads = [n for n in names if n.lower().split()[-1] in tokens]
    return heads[0] if len(heads) == 1 else None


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
        self.last_detections: list[Detection] = []
        self.last_warnings: list[str] = []

    @gpu_operation("Grounding DINO loading")
    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if self.device is None:
            self.device = os.getenv("CV_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
        self._model.eval()  # CPU cache; detect() owns the temporary GPU residency.

    @gpu_operation("Grounding DINO offload")
    def offload(self) -> None:
        if self._model is not None:
            self._model.to("cpu")

    @gpu_operation("Grounding DINO unloading")
    def unload(self) -> None:
        """Free the GPU memory (call before generating the next FLUX.2 Klein candidate)."""
        self.offload()
        self._model = None
        self._processor = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @gpu_operation("Grounding DINO detection")
    def detect(self, image: Image.Image, names: Iterable[str]) -> list[Detection]:
        names = list(names)
        if not names:
            self.last_detections, self.last_warnings = [], []
            return []
        try:
            self.load()
            self._model.to(self.device)
            return self._detect(image, names)
        finally:
            self.offload()

    def _detect(self, image: Image.Image, names: Iterable[str]) -> list[Detection]:
        import torch

        names = list(dict.fromkeys(n for n in names if n))      # unique, keep order
        self.last_detections = []
        self.last_warnings = []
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
        for index, (box, score, phrase) in enumerate(zip(result["boxes"], result["scores"], phrases), 1):
            coords = tuple(float(v) for v in box.tolist())
            confidence = float(score)
            if (not all(math.isfinite(v) for v in (*coords, confidence))
                    or not 0 <= confidence <= 1):
                self.last_warnings.append(f"discarded invalid detector output {index}")
                continue
            x0, y0, x1, y1 = coords
            clipped = (max(0., min(x0, image.width)), max(0., min(y0, image.height)),
                       max(0., min(x1, image.width)), max(0., min(y1, image.height)))
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                self.last_warnings.append(f"discarded empty detector box {index}")
                continue
            label = match_phrase(str(phrase), names)
            if label is None:
                self.last_warnings.append(f"unmapped or ambiguous detector label: {phrase}")
            detections.append(Detection(
                label=label or "",
                box=clipped,
                score=confidence,
                phrase=str(phrase),
                id=f"d{index}",
                uncertain=coords != clipped or label is None,
                notes=(["box clipped at image boundary"] if coords != clipped else [])
                      + (["unresolved class label"] if label is None else []),
            ))
        self.last_detections = detections
        return nms(detections)
