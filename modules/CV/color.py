"""color.py - region-based colour verification (proposal §06 B: HSV thresholds).

CPU only, NumPy + Pillow. For one detected box we:
  1. crop the centre of the box (the edges are mostly background),
  2. name every pixel with a basic colour from its hue / saturation / value,
  3. compare the share of the requested colour with the dominant colour.
Returns pass / fail / unknown; mixed or weak evidence stays unknown.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .output import FAIL, PASS, UNKNOWN

# Requested colour word -> basic colour names that count as a match.
COLOR_SYNONYMS: dict[str, set[str]] = {
    "red": {"red"}, "orange": {"orange"}, "yellow": {"yellow"}, "green": {"green"},
    "blue": {"blue"}, "purple": {"purple"}, "violet": {"purple"}, "pink": {"pink"},
    "brown": {"brown"}, "black": {"black"}, "white": {"white"},
    "gray": {"gray"}, "grey": {"gray"}, "silver": {"gray", "white"},
    "golden": {"yellow", "orange"}, "gold": {"yellow", "orange"},
    "cyan": {"cyan"}, "turquoise": {"cyan"},
}
ACHROMATIC = {"black", "white", "gray"}

CROP_MARGIN = 0.2       # drop 20% of the box on every side
PASS_SHARE = 0.30       # dominant requested color, with at least a 10-point lead
FAIL_SHARE = 0.10       # requested colour < 10% ...
FAIL_DOMINANT = 0.35    # ... and another colour clearly dominates (>= 35%) -> fail


@dataclass
class ColorResult:
    status: str
    dominant: str
    requested_share: float
    shares: dict[str, float]

    def describe(self) -> str:
        top = ", ".join(f"{c} {s:.0%}" for c, s in list(self.shares.items())[:3])
        return f"dominant {self.dominant} ({top})"


def classify_pixels(hsv: np.ndarray) -> np.ndarray:
    """hsv: (..., 3) uint8 array from PIL 'HSV' mode -> array of colour names."""
    h = hsv[..., 0].astype(np.float32) * 360.0 / 255.0
    s = hsv[..., 1].astype(np.float32)
    v = hsv[..., 2].astype(np.float32)

    names = np.full(h.shape, "gray", dtype=object)
    chroma = (s >= 40) & (v >= 50)
    hue_bins = [
        ((h < 15) | (h >= 345), "red"),
        ((h >= 15) & (h < 40), "orange"),
        ((h >= 40) & (h < 70), "yellow"),
        ((h >= 70) & (h < 165), "green"),
        ((h >= 165) & (h < 195), "cyan"),
        ((h >= 195) & (h < 255), "blue"),
        ((h >= 255) & (h < 290), "purple"),
        ((h >= 290) & (h < 345), "pink"),
    ]
    for mask, name in hue_bins:
        names[chroma & mask] = name
    names[chroma & (h >= 10) & (h < 40) & (v < 150)] = "brown"      # dark orange = brown
    names[~chroma & (v > 200)] = "white"
    names[v < 50] = "black"
    return names


def color_shares(image: Image.Image, box: tuple) -> dict[str, float]:
    """Share of each basic colour inside the centre crop of box, largest first."""
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(image.width, x1), min(image.height, y1)
    if x1 <= x0 or y1 <= y0:
        return {}
    dx, dy = (x1 - x0) * CROP_MARGIN, (y1 - y0) * CROP_MARGIN
    crop = image.convert("RGB").crop((int(x0 + dx), int(y0 + dy), int(x1 - dx), int(y1 - dy)))
    if crop.width < 8 or crop.height < 8:
        return {}
    crop.thumbnail((128, 128))                     # speed; colour shares barely change
    names = classify_pixels(np.asarray(crop.convert("HSV")))
    values, counts = np.unique(names, return_counts=True)
    total = counts.sum()
    shares = {str(v): c / total for v, c in zip(values, counts)}
    return dict(sorted(shares.items(), key=lambda kv: -kv[1]))


def check_color(image: Image.Image, box: tuple, requested: str) -> ColorResult:
    accepted = COLOR_SYNONYMS.get(requested.lower())
    shares = color_shares(image, box)
    if not shares:
        return ColorResult(UNKNOWN, "none", 0.0, {})
    dominant, dominant_share = next(iter(shares.items()))
    if accepted is None:                            # colour word we cannot measure (e.g. beige)
        return ColorResult(UNKNOWN, dominant, 0.0, shares)

    share = sum(shares.get(c, 0.0) for c in accepted)
    competing = max((s for c, s in shares.items() if c not in accepted), default=0.)
    # A small matching patch on a differently colored object is not sufficient.
    if dominant in accepted and share >= PASS_SHARE and share - competing >= 0.10:
        status = PASS
    elif share < FAIL_SHARE and dominant not in accepted and dominant_share >= FAIL_DOMINANT:
        status = FAIL
    else:
        status = UNKNOWN
    return ColorResult(status, dominant, share, shares)
