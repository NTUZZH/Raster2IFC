"""Seeded scan-noise models for rendered sheets, with the affine that keeps ground truth aligned.

Every model takes a greyscale sheet (uint8, H x W, 0 black, 255 white) and a seed and
returns the degraded sheet of the same size plus a JSON-ready record of every parameter
drawn.  The only geometric change is a rotation about the sheet centre; the record holds
it as ``affine_px``, a 2 x 3 matrix that maps a point of the clean sheet to the noised
sheet (sheet frame: pixels, x right, y down, origin at the top-left corner of the image,
so pixel i covers [i, i + 1)).  ``transform_map`` applies the same matrix to a renderer
map.json.

Levels:
  clean      identity.
  printscan  rotation, Gaussian blur, a non-uniform grey paper tone and a scanner black
             level, Gaussian sensor noise, JPEG compression (stored as the JPEG itself).
  photocopy  rotation, blur, toner variation and pixel noise, global threshold (binary
             output), line dropout in a few spots, speckle, optional copier streaks.
The parameter ranges live in ``params.json`` next to this file; its SHA-1 is recorded.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

NOISE_LEVELS = ("clean", "printscan", "photocopy")
PARAMS_PATH = Path(__file__).with_name("params.json")


def load_params(path: str | Path | None = None) -> tuple[dict, str]:
    """The noise parameter ranges and the SHA-1 of the file they came from."""
    raw = Path(path or PARAMS_PATH).read_bytes()
    return json.loads(raw), hashlib.sha1(raw).hexdigest()


def derive_seed(*parts) -> int:
    """A 63-bit seed from any sequence of strings and numbers (stable across runs and machines)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


# ----------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------
def rotation_affine(angle_deg: float, size: tuple[int, int]) -> np.ndarray:
    """2 x 3 affine of a rotation by ``angle_deg`` (counter-clockwise as seen on the image)
    about the sheet centre, in the sheet frame (corner-origin pixel coordinates).

    ``size`` is (W, H).  The centre in that frame is (W / 2, H / 2).
    """
    w, h = size
    return cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)


def _warp(gray: np.ndarray, angle_deg: float, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Rotate about the centre, keep the size, fill uncovered corners with white paper.

    cv2 indexes pixel centres at integers, so the same rotation is taken about
    ((W - 1) / 2, (H - 1) / 2) in index coordinates.
    """
    h, w = gray.shape
    if angle_deg == 0.0:
        return gray.copy()
    m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), float(angle_deg), 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def apply_affine_points(pts, affine) -> np.ndarray:
    """Map (N, 2) sheet-frame points through a 2 x 3 affine."""
    a = np.asarray(affine, dtype=float)
    p = np.asarray(pts, dtype=float).reshape(-1, 2)
    return p @ a[:, :2].T + a[:, 2]


def _map_nested(value, a: np.ndarray, ndigits: int = 2):
    """Transform every (x, y) pair in a nested list, keeping the nesting."""
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            x, y = a[:, :2] @ np.array(value, dtype=float) + a[:, 2]
            return [round(float(x), ndigits), round(float(y), ndigits)]
        return [_map_nested(v, a, ndigits) for v in value]
    return value


def transform_map(map_json: dict, affine, level: str, source_sha1: str | None = None) -> dict:
    """A copy of a renderer map.json moved into the frame of the noised sheet.

    Every primitive key ending in ``_px`` is mapped through ``affine``; the sheet's
    ``model_to_px`` becomes affine . model_to_px and ``px_to_model`` its inverse;
    ``px_per_m`` is unchanged (rotation only).  The sheet record gains ``image_noise``
    (level, affine_px, image_rotation_deg, source map SHA-1).
    """
    a = np.asarray(affine, dtype=float)
    out = copy.deepcopy(map_json)
    for prim in out.get("primitives", []):
        for key in list(prim):
            if key.endswith("_px"):
                prim[key] = _map_nested(prim[key], a)
    sheet = out["sheet"]
    a3 = np.vstack([a, [0.0, 0.0, 1.0]])
    m2p = np.vstack([np.asarray(sheet["model_to_px"], dtype=float), [0.0, 0.0, 1.0]])
    new = a3 @ m2p
    sheet["model_to_px"] = np.round(new[:2], 9).tolist()
    sheet["px_to_model"] = np.round(np.linalg.inv(new)[:2], 9).tolist()
    rot = float(np.degrees(np.arctan2(-a[1, 0], a[0, 0])))
    sheet["image_noise"] = {"level": level, "affine_px": np.round(a, 9).tolist(),
                            "image_rotation_deg": round(rot, 6), "source_map_sha1": source_sha1,
                            "note": "affine_px maps the clean render's pixels to this sheet's pixels"}
    return out


# ----------------------------------------------------------------------------------------
# Random fields
# ----------------------------------------------------------------------------------------
def _uniform(rng: np.random.Generator, lo_hi) -> float:
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def _smooth_field(rng: np.random.Generator, shape: tuple[int, int], cells) -> np.ndarray:
    """A smooth zero-mean, unit-peak random field: cell-grid noise upsampled bicubically."""
    h, w = shape
    gw, gh = int(cells[0]), int(cells[1])
    g = rng.normal(size=(gh + 2, gw + 2)).astype(np.float32)
    big = cv2.resize(g, (w + 2 * w // gw, h + 2 * h // gh), interpolation=cv2.INTER_CUBIC)
    oy, ox = h // gh, w // gw
    f = big[oy:oy + h, ox:ox + w]
    f = f - f.mean()
    return f / max(float(np.abs(f).max()), 1e-6)


def _grain(rng: np.random.Generator, shape: tuple[int, int], sigma_px: float) -> np.ndarray:
    """Unit-variance Gaussian noise correlated over about ``sigma_px`` pixels."""
    g = rng.normal(size=shape).astype(np.float32)
    if sigma_px > 0:
        g = cv2.GaussianBlur(g, (0, 0), float(sigma_px))
    return g / max(float(g.std()), 1e-6)


# ----------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------
def noise_clean(gray: np.ndarray, rng: np.random.Generator, p: dict) -> tuple[np.ndarray, dict, None]:
    return gray.copy(), {"rotation_deg": 0.0}, None


def noise_printscan(gray: np.ndarray, rng: np.random.Generator, p: dict) -> tuple[np.ndarray, dict, bytes]:
    """Print then flatbed scan: slight skew, optical blur, grey paper, scanner black, sensor
    noise, JPEG compression.  Returns the decoded image and the JPEG bytes it decodes from."""
    h, w = gray.shape
    rec = {"rotation_deg": round(_uniform(rng, p["rotation_deg"]), 4),
           "blur_sigma_px": round(_uniform(rng, p["blur_sigma_px"]), 4),
           "paper_grey": round(_uniform(rng, p["paper_grey"]), 3),
           "paper_field_amp": round(_uniform(rng, p["paper_field_amp"]), 3),
           "lamp_gradient_amp": round(_uniform(rng, p["lamp_gradient_amp"]), 3),
           "lamp_gradient_angle_deg": round(float(rng.uniform(0, 360)), 3),
           "ink_grey": round(_uniform(rng, p["ink_grey"]), 3),
           "ink_field_amp": round(_uniform(rng, p["ink_field_amp"]), 4),
           "ink_grain_amp": round(_uniform(rng, p["ink_grain_amp"]), 4),
           "paper_mottle_amp": round(_uniform(rng, p["paper_mottle_amp"]), 3),
           "paper_mottle_sigma_px": round(_uniform(rng, p["paper_mottle_sigma_px"]), 3),
           "noise_sigma": round(_uniform(rng, p["noise_sigma"]), 4),
           "jpeg_quality": int(rng.integers(p["jpeg_quality"][0], p["jpeg_quality"][1] + 1))}
    img = _warp(gray, rec["rotation_deg"])
    img = cv2.GaussianBlur(img, (0, 0), rec["blur_sigma_px"])
    dark = (255.0 - img.astype(np.float32)) / 255.0
    dark *= 1.0 - rec["ink_field_amp"] * (0.5 + 0.5 * _smooth_field(rng, (h, w), p["ink_field_cells"]))
    dark *= 1.0 + rec["ink_grain_amp"] * _grain(rng, (h, w), p["ink_grain_sigma_px"])
    dark = np.clip(dark, 0.0, 1.0)
    field = _smooth_field(rng, (h, w), p["paper_field_cells"])
    t = np.radians(rec["lamp_gradient_angle_deg"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = ((xx - w / 2) * np.cos(t) + (yy - h / 2) * np.sin(t)) / (0.5 * np.hypot(w, h))
    paper = rec["paper_grey"] + rec["paper_field_amp"] * field - rec["lamp_gradient_amp"] * grad
    paper += rec["paper_mottle_amp"] * _grain(rng, (h, w), rec["paper_mottle_sigma_px"])
    paper = np.minimum(paper, 254.0)
    out = paper - dark * (paper - rec["ink_grey"])
    out += rng.normal(0.0, rec["noise_sigma"], size=(h, w)).astype(np.float32)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rec["jpeg_quality"]])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out, rec, buf.tobytes()


def noise_photocopy(gray: np.ndarray, rng: np.random.Generator, p: dict) -> tuple[np.ndarray, dict, None]:
    """Photocopy then black-and-white scan: skew, copier blur, uneven toner, a global
    threshold (binary result), thin strokes dropping out in a few spots, speckle and,
    sometimes, intermittent vertical drum streaks."""
    h, w = gray.shape
    rec = {"rotation_deg": round(_uniform(rng, p["rotation_deg"]), 4),
           "blur_sigma_px": round(_uniform(rng, p["blur_sigma_px"]), 4),
           "toner_field_amp": round(_uniform(rng, p["toner_field_amp"]), 4),
           "pixel_noise_sigma": round(_uniform(rng, p["pixel_noise_sigma"]), 4),
           "edge_wobble_sigma": round(_uniform(rng, p["edge_wobble_sigma"]), 4),
           "threshold_darkness": round(_uniform(rng, p["threshold_darkness"]), 4)}
    img = _warp(gray, rec["rotation_deg"])
    img = cv2.GaussianBlur(img, (0, 0), rec["blur_sigma_px"])
    dark = (255.0 - img.astype(np.float32)) / 255.0
    dark *= 1.0 + rec["toner_field_amp"] * _smooth_field(rng, (h, w), p["toner_field_cells"])

    # line dropout: Gaussian fades centred on inked pixels, deep enough to break thin
    # strokes (whose peak darkness after blur is below 1) while thick walls survive
    n_spots = int(rng.integers(p["dropout_spots"][0], p["dropout_spots"][1] + 1))
    ink_idx = np.flatnonzero(dark.ravel() > 0.3)
    spots = []
    if len(ink_idx) and n_spots:
        yy_s = np.arange(h, dtype=np.float32)[:, None]
        xx_s = np.arange(w, dtype=np.float32)[None, :]
        for k in rng.choice(ink_idx, size=n_spots, replace=len(ink_idx) < n_spots):
            cy, cx = divmod(int(k), w)
            r = _uniform(rng, p["dropout_radius_px"])
            depth = _uniform(rng, p["dropout_depth"])
            spots.append([cx, cy, round(r, 2), round(depth, 4)])
            y0, y1 = max(0, int(cy - 3 * r)), min(h, int(cy + 3 * r) + 1)
            x0, x1 = max(0, int(cx - 3 * r)), min(w, int(cx + 3 * r) + 1)
            g = np.exp(-(((yy_s[y0:y1] - cy) ** 2 + (xx_s[:, x0:x1] - cx) ** 2) / (2 * r * r)))
            dark[y0:y1, x0:x1] *= 1.0 - depth * g
    rec["dropout_spots"] = spots

    # toner grain (correlated over about a pixel) and a coarser wobble, so thresholded
    # edges come out ragged in small runs and line widths vary along a stroke
    dark += rec["pixel_noise_sigma"] * _grain(rng, (h, w), p["grain_sigma_px"])
    dark += rec["edge_wobble_sigma"] * _grain(rng, (h, w), p["edge_wobble_scale_px"])
    ink = dark > rec["threshold_darkness"]

    # speckle: pepper on paper and salt in ink.  A share of the dots is toner scatter in a
    # band around the strokes, the rest falls in patches set by a smooth field; a share of
    # the dots is grown to 2 x 2
    frac = _uniform(rng, p["speckle_fraction"])
    rec["speckle_fraction"] = round(frac, 6)
    near_share = p["speckle_near_ink_share"]
    band = cv2.dilate(ink.astype(np.uint8), np.ones((2 * p["speckle_band_px"] + 1,) * 2, np.uint8)) > 0
    band &= ~ink
    patch = np.exp(p["speckle_patch_contrast"] * _smooth_field(rng, (h, w), p["speckle_field_cells"]))
    dens = (1.0 - near_share) * frac * patch / max(float(patch.mean()), 1e-9)
    if band.any():
        dens = dens + band * (near_share * frac * h * w / float(band.sum()))
    hit = rng.random((h, w), dtype=np.float32) < dens
    big = hit & (rng.random((h, w), dtype=np.float32) < p["speckle_big_share"])
    hit |= cv2.dilate(big.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    ink ^= hit

    # copier streaks: thin vertical lines, on in random runs along y
    streaks = []
    if rng.random() < p["streak_probability"]:
        for _ in range(int(rng.integers(p["streak_count"][0], p["streak_count"][1] + 1))):
            x = int(rng.integers(0, w))
            sw = int(rng.integers(p["streak_width_px"][0], p["streak_width_px"][1] + 1))
            cov = _uniform(rng, p["streak_coverage"])
            prof = cv2.resize(rng.normal(size=(max(h // 40, 2), 1)).astype(np.float32), (1, h),
                              interpolation=cv2.INTER_LINEAR).ravel()
            on = prof > np.quantile(prof, 1.0 - cov)
            # a drum streak drifts sideways by a pixel or so and is only partly inked, so it
            # reads as a smear and not as a drawn dashed line
            drift = cv2.resize(rng.normal(size=(max(h // 200, 2), 1)).astype(np.float32), (1, h),
                               interpolation=cv2.INTER_CUBIC).ravel()
            xs = np.clip(np.rint(x + drift)[:, None] + np.arange(sw)[None, :], 0, w - 1).astype(int)
            fill = (rng.random((h, sw)) < p["streak_fill"]) & on[:, None]
            rows = np.repeat(np.arange(h)[:, None], sw, axis=1)
            ink[rows[fill], xs[fill]] = True
            streaks.append([x, sw, round(cov, 4)])
    rec["streaks"] = streaks
    out = np.where(ink, 0, 255).astype(np.uint8)
    return out, rec, None


_MODELS = {"clean": noise_clean, "printscan": noise_printscan, "photocopy": noise_photocopy}


def apply_noise(gray: np.ndarray, level: str, seed: int, params: dict | None = None,
                params_sha1: str | None = None, return_encoded: bool = False):
    """Degrade a greyscale sheet with one noise level.

    Returns (image uint8 H x W, record), or (image, record, encoded) with
    ``return_encoded``: ``encoded`` is the JPEG byte string the print-scan image was decoded
    from (store it as is; it decodes to exactly ``image``), None for the other levels.  The record holds the level, the seed, every
    parameter drawn, ``affine_px`` (2 x 3, clean sheet px -> noised sheet px), the image
    size and the SHA-1 of the parameter file.  Deterministic for a given seed and params.
    """
    if level not in _MODELS:
        raise ValueError(f"unknown noise level {level!r}; expected one of {NOISE_LEVELS}")
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("expected a greyscale uint8 image")
    if params is None:
        params, params_sha1 = load_params()
    rng = np.random.default_rng(int(seed))
    img, drawn, encoded = _MODELS[level](gray, rng, params.get(level, {}))
    h, w = gray.shape
    aff = rotation_affine(drawn["rotation_deg"], (w, h))
    rec = {"level": level, "seed": int(seed), "params_version": params.get("version"),
           "params_sha1": params_sha1, "image_size_px": [w, h], "drawn": drawn,
           "affine_px": np.round(aff, 9).tolist(),
           "frame": "sheet px, corner origin, x right, y down; affine maps clean -> noised",
           "stored_as": "jpeg" if encoded is not None else "png"}
    return (img, rec, encoded) if return_encoded else (img, rec)
