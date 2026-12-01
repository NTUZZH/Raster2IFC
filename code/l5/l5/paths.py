"""Project paths resolved from this file; nothing else in the package hard-codes a machine path."""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent          # .../code/l5/l5
CODE_DIR = PACKAGE_DIR.parent                           # .../code/l5
PROJECT_ROOT = CODE_DIR.parent.parent                   # .../PaperL5
SCHEMA_DIR = PROJECT_ROOT / "schema"
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
RENDERER_DIR = PROJECT_ROOT / "code" / "renderer"
STAGE0_DIR = PROJECT_ROOT / "stage0"

# Interpreter that runs code/renderer/render.py: the interpreter running this package
# (the l5 environment), unless L5_RENDER_PYTHON names another one.
import os as _os
import sys as _sys
RENDER_PYTHON = Path(_os.environ.get("L5_RENDER_PYTHON", _sys.executable))
RENDERER_SCRIPT = RENDERER_DIR / "render.py"
# The render-back that verification uses: render.py plus the built railings drawn as below-cut outlines.
RENDER_BACK_SCRIPT = RENDERER_DIR / "render_back.py"
RENDERED_DIR = DATA_DIR / "rendered"
