"""similarity.py - prompt-image semantic similarity with pretrained CLIP (no training).

CLIPScore-style number: 100 x cosine(text embedding, image embedding), clipped at 0.
Typical values: ~20 unrelated, ~30+ a good match. It is a global "does this look like
the prompt" signal and a tie-break between candidates; it does NOT verify counts,
colours or positions (CLIP is weak at those), so it is kept out of the check score.

Model: openai/clip-vit-base-patch32 (~0.6 GB), runs on CPU or a small GPU.
"""
from __future__ import annotations

import os
from typing import Optional

from PIL import Image

MODEL_ID = os.getenv("CV_CLIP_ID", "openai/clip-vit-base-patch32")


def _as_tensor(features):
    """Some transformers versions return a model output object instead of a tensor."""
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        if hasattr(features, attr) and getattr(features, attr) is not None:
            return getattr(features, attr)
    return features


class ClipSimilarity:
    def __init__(self, model_id: str = MODEL_ID, device: Optional[str] = None):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = CLIPProcessor.from_pretrained(self.model_id)
        self._model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def score(self, image: Image.Image, text: str) -> float:
        import torch

        self.load()
        inputs = self._processor(
            text=[text], images=image.convert("RGB"), return_tensors="pt",
            padding=True, truncation=True,      # CLIP reads at most 77 tokens
        ).to(self.device)
        with torch.no_grad():
            img = self._model.get_image_features(pixel_values=inputs["pixel_values"])
            txt = self._model.get_text_features(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            )
        img, txt = _as_tensor(img), _as_tensor(txt)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        cosine = float((img * txt).sum())
        return max(cosine, 0.0) * 100.0
