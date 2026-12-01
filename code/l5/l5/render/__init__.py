"""Rendered benchmark: IFC storeys drawn as A3 sheets, degraded by seeded scan models.

Modules: ``sheet`` (wrapper over the drafting renderer in code/renderer), ``noise``
(clean, print-scan and photocopy models with the affine that keeps the ground truth
aligned), ``benchmark`` (the generator writing data/rendered/...).
"""
from .sheet import render_sheet, list_storeys, plan_fit  # noqa: F401
from .noise import apply_noise, NOISE_LEVELS  # noqa: F401
