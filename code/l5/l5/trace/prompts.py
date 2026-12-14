"""Prompt templates (l5/trace/prompts/*.txt, copied unchanged from Stage 0), their hashes, and the
placeholder fillers ported from stage0_src/run_raster.py (`fmt`, `scale_hint`, `room_hint`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PARAMS_PATH = Path(__file__).resolve().parent / "params.json"
VARIANTS_PATH = Path(__file__).resolve().parent / "variants.json"
STAGES = ("detect", "trace", "focus", "fix")
BASIS_WORDS = {"scalebar": "a scale bar", "dimension": "a dimension string", "doors": "the door openings"}


def variant_spec(variant: str = "default") -> dict:
    """The representation variant of the ablation (variants.json): 'default', 'polygon' or 'onecall'."""
    specs = json.loads(VARIANTS_PATH.read_text())
    if variant not in specs:
        raise ValueError(f"unknown variant {variant!r}; known: {sorted(specs)}")
    return specs[variant]


def apply_arm_effort(p: dict, arm: str | None) -> dict:
    """Set every stage's reasoning effort to params['effort_by_arm'][arm] when the arm has an entry (the
    other arms keep the per-stage words); the applied override is recorded in params['effort_override']."""
    w = (p.get("effort_by_arm") or {}).get(arm) if arm else None
    if not w:
        return p
    for k in ("detect", "trace", "refine", "onecall"):
        if isinstance(p.get(k), dict) and "effort" in p[k]:
            p[k]["effort"] = w
    p["effort_override"] = {"arm": arm, "effort": w}
    return p


def load_params(path: str | Path | None = None, variant: str = "default", arm: str | None = None) -> dict:
    """The trace module's parameters (image sizes, reasoning effort and output budget per stage, gate).

    For a variant other than 'default' the variant's settings are added: params['variant'] (its name),
    trace.prompt and refine.fix_prompt (template names), trace/refine.wall_format ('axis' or 'polygon')
    and min_points (corners of a wall outline), params['guard'] (false) and params['onecall'] (the single call's image size and budget).
    The default parameters carry none of these keys and are exactly params.json. With `arm`, an entry of
    params['effort_by_arm'] for that arm replaces every stage's effort word (apply_arm_effort)."""
    p = json.loads(Path(path or PARAMS_PATH).read_text())
    if variant == "default":
        return apply_arm_effort(p, arm)
    v = variant_spec(variant)
    p["variant"] = variant
    p["guard"] = bool(v["guard"])
    if v.get("onecall"):
        p["onecall"] = dict(v["call"], prompt=v["prompts"]["onecall"])
        return apply_arm_effort(p, arm)
    mp = int((v.get("polygon") or {}).get("min_points", 4))
    p["trace"].update(prompt=v["prompts"]["trace"], wall_format=v["wall_format"], min_points=mp)
    p["refine"].update(fix_prompt=v["prompts"]["fix"], wall_format=v["wall_format"], min_points=mp)
    return apply_arm_effort(p, arm)


def template(stage: str) -> str:
    return (PROMPT_DIR / f"{stage}.txt").read_text()


def prompt_hashes(variant: str = "default") -> dict:
    """Template name -> SHA-1 of the template file bytes (recorded in contract.prompt_hashes). The default
    variant gives the four stage names detect, trace, focus, fix."""
    names = STAGES if variant == "default" else tuple(variant_spec(variant)["prompts"].values())
    return {s: hashlib.sha1((PROMPT_DIR / f"{s}.txt").read_bytes()).hexdigest() for s in names}


def fmt(stage: str, **kw) -> str:
    """Fill the {NAME} placeholders of a template (floats also fill {NAME:.1f} and {NAME:.0f})."""
    s = template(stage)
    for k, v in kw.items():
        if isinstance(v, float):
            s = s.replace("{%s:.1f}" % k, f"{v:.1f}").replace("{%s:.0f}" % k, f"{v:.0f}")
        s = s.replace("{%s}" % k, str(v))
    return s


def scale_hint(pxm: float | None, basis: str | None, long: bool = True) -> str:
    """The scale sentence of the trace, focus and fix prompts; pxm in pixels per metre of the SENT image."""
    if not pxm:
        return ("The drawing scale is not known; measure each wall thickness on the drawn band itself." if long
                else "The drawing scale is not known.")
    if not long:
        return f"The drawing scale is estimated at about {pxm:.1f} pixels per metre."
    return (f"The drawing scale in this crop is estimated at about {pxm:.1f} pixels per metre (from {basis}; the "
            f"estimate may be off by 20 %), so typical walls are 0.1 to 0.4 m thick, about {0.1 * pxm:.0f} to "
            f"{0.4 * pxm:.0f} pixels. Measure each wall thickness on the drawn band itself.")


def room_hint(labels: list[dict], frame) -> str:
    """The room-label sentence of the trace prompt. labels: [{'name', 'anchor': [x, y] sheet px}]; only
    labels inside the crop window are listed, at their sent-frame position (rounded to integers)."""
    rr = []
    for r in labels or []:
        try:
            ax, ay = float(r["anchor"][0]), float(r["anchor"][1])
            if frame.x0 <= ax <= frame.x1 and frame.y0 <= ay <= frame.y1:
                rr.append(f'"{r["name"]}" at ({(ax - frame.x0) * frame.scale:.0f}, '
                          f'{(ay - frame.y0) * frame.scale:.0f})')
        except Exception:
            continue
    if not rr:
        return ""
    return "\nRoom labels found on this plan (name and approximate text centre in this crop): " + "; ".join(rr) + ".\n"
