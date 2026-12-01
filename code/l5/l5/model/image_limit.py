"""The Anthropic interface's image limit and the scale at which an image fits it.

The interface resamples an image whose long side exceeds 2576 px (AnthropicMessages.max_long_side) or whose
28 px patch grid ceil(W / 28) x ceil(H / 28) exceeds 4784 patches (about 3.75 megapixels). Both limits are those of
the interface's documentation; the patch rule was confirmed with the token-counting endpoint for claude-sonnet-5-5
(an image within it is counted at exactly its patch grid plus 3 tokens, every larger one at about 4,760 tokens). A
resampled image no longer has the pixel frame stated to the model. fit_scale gives the largest scale at which a
region fits, so that the sender can resize the image itself and state the scale; image_fits tests a size.
"""
from __future__ import annotations

import math

from .adapters import AnthropicMessages

ANTHROPIC_IMAGE_LIMIT = {"max_long_side": AnthropicMessages.max_long_side, "max_image_tokens": 4784, "patch_px": 28}


def image_fits(size, limit: dict | None) -> bool:
    """True when an image of size (W, H) px fits `limit` ({'max_long_side', 'max_image_tokens', 'patch_px'};
    None: always)."""
    if not limit:
        return True
    W, H = int(size[0]), int(size[1])
    P, N = limit.get("patch_px"), limit.get("max_image_tokens")
    return max(W, H) <= int(limit["max_long_side"]) and (not (P and N) or math.ceil(W / P) * math.ceil(H / P) <= N)


def fit_scale(w: int, h: int, s: float, limit: dict | None) -> float:
    """The largest scale <= s at which a w x h px region, resized to (round(w k), round(h k)), fits `limit`;
    s unchanged when it fits already or when limit is None."""
    if not limit or image_fits((max(1, round(w * s)), max(1, round(h * s))), limit):
        return s
    L = max(w, h)
    n = min(int(round(L * s)), int(limit["max_long_side"]))
    while n > 1 and not image_fits((max(1, round(w * n / L)), max(1, round(h * n / L))), limit):
        n -= 1
    return min(s, n / L)


def fit_long_side(size, n: int, limit: dict | None) -> int:
    """The largest long side <= n at which an image of `size`, resized to that long side as
    l5.io.sheet.resize_long_side does (factor n / max(size), sizes rounded), fits `limit`; n when it fits already
    or when limit is None."""
    W, H = int(size[0]), int(size[1])
    L = max(W, H)
    while limit and n > 1 and not image_fits((round(W * n / L), round(H * n / L)), limit):
        n -= 1
    return int(n)
