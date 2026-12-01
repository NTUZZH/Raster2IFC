"""Loading an input drawing (PNG, JPEG or one PDF page) as a `Sheet`, and the image-size helpers.

Frame: the sheet frame is the pixel grid of the loaded image (x right, y down, origin top-left). Every
geometry state is stored in this frame (ARCHITECTURE.md, "Frames and units").
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CANVAS = 1024                     # canvas-1024-v1 side length, canvas pixels
PDF_DPI = 300                     # rasterisation resolution of a PDF page, dots per inch

Image.MAX_IMAGE_PIXELS = None     # A0 sheets at 300 dpi exceed PIL's default bomb guard


@dataclass
class Sheet:
    """One input drawing.

    gray: uint8 array H x W (sheet frame). rgb: uint8 array H x W x 3, or None when the source is a
    single-channel image. size: [W, H] in sheet pixels. dpi: from the file metadata or the PDF
    rasterisation, else None. sha1: SHA-1 of the input file bytes (the PDF file for a PDF page).
    """
    gray: np.ndarray
    rgb: np.ndarray | None
    path: str
    size: list[int]
    dpi: float | None
    sha1: str
    page: int | None = None

    def image(self) -> Image.Image:
        """The image sent to a model: mode 'L' for a single-channel source, else 'RGB' (Stage 0 rule)."""
        return Image.fromarray(self.rgb, "RGB") if self.rgb is not None else Image.fromarray(self.gray, "L")

    def sheet_dict(self) -> dict:
        """The `sheet` record of a geometry-v1 state."""
        return {"path": self.path, "size_px": list(self.size), "dpi": self.dpi, "sha1": self.sha1,
                **({"page": self.page} if self.page is not None else {})}


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _from_pil(im: Image.Image) -> tuple[np.ndarray, np.ndarray | None]:
    """Stage 0 rule (run_raster.prepare): keep mode 'L' as is, convert every other mode to 'RGB'."""
    if im.mode == "L":
        return np.asarray(im).copy(), None
    rgb = im.convert("RGB")
    return np.asarray(rgb.convert("L")).copy(), np.asarray(rgb).copy()


def _dpi_of(im: Image.Image) -> float | None:
    d = im.info.get("dpi")
    try:
        return float(d[0]) if d and float(d[0]) > 0 else None
    except (TypeError, ValueError, IndexError):
        return None


def _pdf_page_image(path: Path, page: int, dpi: int) -> Image.Image:
    """Rasterise one PDF page (1-based) at `dpi` with pdftoppm, else PyMuPDF; raise when neither exists."""
    if shutil.which("pdftoppm"):
        with tempfile.TemporaryDirectory() as td:
            stem = Path(td) / "page"
            subprocess.run(["pdftoppm", "-r", str(dpi), "-f", str(page), "-l", str(page), "-png", "-singlefile",
                            str(path), str(stem)], check=True, capture_output=True)
            with Image.open(f"{stem}.png") as im:
                im.load()
                return im.copy()
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise RuntimeError(f"cannot rasterise {path}: neither pdftoppm (poppler-utils) nor PyMuPDF is "
                           "installed") from e
    doc = fitz.open(str(path))
    pix = doc[page - 1].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def load_sheet(path: str | Path, page: int = 1, pdf_dpi: int = PDF_DPI) -> Sheet:
    """Load a PNG/JPEG (any PIL-readable raster) or page `page` (1-based) of a PDF as a Sheet.

    A PDF page is rasterised at `pdf_dpi` (default 300) and `dpi` records that value.
    """
    p = Path(path).resolve()
    if p.suffix.lower() == ".pdf":
        im = _pdf_page_image(p, page, pdf_dpi)
        dpi, pg = float(pdf_dpi), page
    else:
        with Image.open(p) as f:
            f.load()
            im = f.copy()
            dpi = _dpi_of(f)
        pg = None
    gray, rgb = _from_pil(im)
    h, w = gray.shape
    return Sheet(gray=gray, rgb=rgb, path=str(p), size=[int(w), int(h)], dpi=dpi, sha1=_sha1(p), page=pg)


def resize_long_side(img: Image.Image, n: int, allow_enlarge: bool = False) -> tuple[Image.Image, float]:
    """Resize so the long side is `n` pixels (LANCZOS); return (image, factor) with new_px = factor * old_px.

    Never enlarges unless `allow_enlarge` (the detect stage of Stage 0 resizes to exactly 2048 px, also
    upwards; see l5/trace/detect.py). The new size is (round(W f), round(H f)).
    """
    w, h = img.size
    f = n / max(w, h)
    if f >= 1.0 and not allow_enlarge:
        return img, 1.0
    return img.resize((round(w * f), round(h * f)), Image.LANCZOS), f


def canvas_scale(size: list[int] | tuple[int, int]) -> float:
    """Canvas factor s = 1024 / max(W, H): a sheet point (x, y) maps to canvas point (s x, s y)."""
    return CANVAS / max(size[0], size[1])


# name used in ARCHITECTURE.md
sheet_to_canvas = canvas_scale
