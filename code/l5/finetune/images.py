"""Re-creating the image the local arm sends for one call, from the sheet and the pipeline's operations."""
from __future__ import annotations

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def sent_image(spec: dict) -> Image.Image:
    """The sheet as the pipeline loads it (mode L kept, any other mode converted to RGB), cropped to spec['crop']
    when given, resized with LANCZOS to spec['resize'] when the size differs, then pasted at the top-left of a
    white spec['pad'] square (RGB), as OpenAICompatible(pad_square=True) does."""
    with Image.open(spec["path"]) as f:
        f.load()
        im = f.copy()
    if im.mode != "L":
        im = im.convert("RGB")
    if spec.get("crop"):
        im = im.crop(tuple(spec["crop"]))
    size = tuple(spec["resize"])
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    S = int(spec["pad"])
    if max(im.size) <= S and im.size != (S, S):
        c = Image.new("RGB", (S, S), (255, 255, 255))
        c.paste(im.convert("RGB"), (0, 0))
        return c
    return im.convert("RGB")
