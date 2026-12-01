"""Detect, trace and render-back refinement with a frozen multimodal model.

Prompt templates in l5/trace/prompts/ (unchanged Stage 0 text), parameters in l5/trace/params.json.
"""
from .detect import PlanSeed, detect, detect_image, seeds_from_reply
from .parse import clean_cols, clean_rooms, clean_segs, clean_walls, parse_boxes, parse_json
from .pipeline import contract, dry_sheet, run_sheet
from .prompts import load_params, prompt_hashes
from .refine import refine
from .tracing import plan_from_reply, trace

__all__ = ["PlanSeed", "detect", "detect_image", "seeds_from_reply", "clean_cols", "clean_rooms", "clean_segs",
           "clean_walls", "parse_boxes", "parse_json", "contract", "dry_sheet", "run_sheet", "load_params",
           "prompt_hashes", "refine", "plan_from_reply", "trace"]
