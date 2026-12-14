"""The sent frame of the trace and refine calls, and its conversion to the sheet frame.

sent_px = scale * (sheet_px - (x0, y0)) inside the crop window [x0, x1) x [y0, y1) (integers, sheet px);
sheet_px = sent_px / scale + (x0, y0), the same float expression as l5.state.from_stage0, so a state traced
here and a converted Stage 0 state agree to the last bit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..state import Crop


@dataclass
class SentFrame:
    x0: int
    y0: int
    x1: int
    y1: int
    scale: float              # sent px per sheet px (<= 1, the crop is never enlarged)
    sent_size: list[int]      # [w, h] of the sent image

    def to_sheet(self, p) -> list[float]:
        return [float(p[0]) / self.scale + self.x0, float(p[1]) / self.scale + self.y0]

    def to_sent(self, q) -> list[float]:
        return [(float(q[0]) - self.x0) * self.scale, (float(q[1]) - self.y0) * self.scale]

    __call__ = to_sent        # used as a point transform by l5.raster.union_walls_columns

    def box_to_sheet(self, b) -> list[float]:
        return self.to_sheet(b[:2]) + self.to_sheet(b[2:])

    def crop_record(self) -> Crop:
        return Crop(x0=self.x0, y0=self.y0, x1=self.x1, y1=self.y1, scale=self.scale,
                    sent_size=list(self.sent_size))

    @classmethod
    def from_crop(cls, c: Crop) -> "SentFrame":
        return cls(c.x0, c.y0, c.x1, c.y1, c.scale, list(c.sent_size))


def crop_from_box(full: Image.Image, box_sheet: list[float], max_edge: int, pad_frac: float = 0.03,
                  min_px: int = 16, limit: dict | None = None) -> tuple[Image.Image, SentFrame]:
    """The trace image: the box (sheet px) padded by `pad_frac` of its size on each side, clipped to the
    sheet, at full resolution with the long side capped at `max_edge` (never enlarged). A window smaller
    than `min_px` in either direction falls back to the whole sheet (Stage 0 rule). `limit` (the adapter's
    image_limit, None = none): the scale is lowered further until the image fits it (l5.model.image_limit)."""
    w, h = full.size
    x0, y0 = min(box_sheet[0], box_sheet[2]), min(box_sheet[1], box_sheet[3])
    x1, y1 = max(box_sheet[0], box_sheet[2]), max(box_sheet[1], box_sheet[3])
    px, py = pad_frac * (x1 - x0), pad_frac * (y1 - y0)
    cx0, cy0 = max(0, int(x0 - px)), max(0, int(y0 - py))
    cx1, cy1 = min(w, int(np.ceil(x1 + px))), min(h, int(np.ceil(y1 + py)))
    if cx1 - cx0 < min_px or cy1 - cy0 < min_px:
        cx0, cy0, cx1, cy1 = 0, 0, w, h
    crop = full.crop((cx0, cy0, cx1, cy1))
    sc = min(1.0, max_edge / max(crop.size))
    if limit:
        from ..model.image_limit import fit_scale
        sc = fit_scale(crop.size[0], crop.size[1], sc, limit)
    if sc < 1.0:
        crop = crop.resize((round(crop.size[0] * sc), round(crop.size[1] * sc)), Image.LANCZOS)
    return crop, SentFrame(cx0, cy0, cx1, cy1, sc, list(crop.size))


def crop_image(full: Image.Image, frame: SentFrame) -> Image.Image:
    """Re-create the sent image of a frame from the sheet image (deterministic, same as crop_from_box)."""
    crop = full.crop((frame.x0, frame.y0, frame.x1, frame.y1))
    if frame.scale < 1.0:
        crop = crop.resize((round(crop.size[0] * frame.scale), round(crop.size[1] * frame.scale)), Image.LANCZOS)
    return crop
