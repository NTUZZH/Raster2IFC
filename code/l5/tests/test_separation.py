"""Rule G7: producer code never reads ground truth and never imports the scorers.

Scans every .py file under l5/ except l5/eval/ and l5/verify/:
1. imports: a module that imports l5.eval (absolute or relative, any form) fails; a module that imports
   l5.verify fails unless it is l5/trace/refine*.py (the documented render-back loop, whose inputs are
   the drawing and the current state only), l5/pipeline.py (the orchestrator, which runs the verification
   stage after the build; it never imports l5.eval), l5/algorithms.py (the entry points of the two algorithms:
   dgca is the verification itself, on the drawing, the IR and the built model; it never imports l5.eval) or
   l5/agent/*.py (the re-inspection layer, which screens
   its working copy of the record against the drawing with the same verification; inputs are the drawing,
   the source run's record and its screen only);
2. string literals (docstrings excluded): a literal containing "/gt/" fails everywhere; a literal
   containing "ground_truth" fails in io, raster, model, trace and measure. In build and render the bare
   value "ground_truth" is allowed (it is the schema's label for a state built from the renderer's
   map.json, set by build.state_from_map, and the render module's ground-truth export), but a path-like
   literal ("ground_truth/" or "/ground_truth") still fails; l5/state.py and l5/paths.py are the schema and
   path helpers and only the path-like rule applies to them.
"""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "l5"
SCORERS = ("eval", "verify")
STRICT = ("io", "raster", "model", "trace", "measure")


def _module_parts(path: Path) -> list[str]:
    return ["l5"] + list(path.relative_to(PKG).with_suffix("").parts)


def _resolve(node: ast.ImportFrom, path: Path) -> str:
    """Absolute module name of a `from ... import` (relative levels resolved against the file's package)."""
    if node.level == 0:
        return node.module or ""
    package = _module_parts(path)[:-1]          # l5/trace/refine.py and l5/trace/__init__.py -> l5.trace
    base = package[:len(package) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def imported(path: Path) -> set[str]:
    """Absolute names of every module imported by the file (including `from x import y` -> x.y)."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mod = _resolve(node, path)
            out.add(mod)
            out |= {f"{mod}.{a.name}" for a in node.names}
    return out


def literals(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docs.add(id(first.value))
    return [(n.lineno, n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def producer_files() -> list[Path]:
    return [p for p in sorted(PKG.rglob("*.py"))
            if p.relative_to(PKG).parts[0] not in SCORERS and "__pycache__" not in p.parts]


def _top(p: Path) -> str:
    return p.relative_to(PKG).with_suffix("").parts[0]


def test_resolver_sees_relative_imports():
    p = PKG / "trace" / "refine.py"
    assert "l5.model" in imported(p) and "l5.raster" in imported(p)


def test_no_scorer_imports():
    hits = []
    for p in producer_files():
        for name in imported(p):
            if name == "l5.eval" or name.startswith("l5.eval."):
                hits.append(f"{p.relative_to(PKG)} imports {name}")
            if name == "l5.verify" or name.startswith("l5.verify."):
                if not ((p.parent.name == "trace" and p.name.startswith("refine")) or p == PKG / "pipeline.py"
                        or p == PKG / "algorithms.py" or p.parent == PKG / "agent"):
                    hits.append(f"{p.relative_to(PKG)} imports {name}")
    assert not hits, "\n".join(hits)


def test_no_ground_truth_literals():
    hits = []
    for p in producer_files():
        strict = _top(p) in STRICT
        for line, s in literals(p):
            pathlike = "/gt/" in s or "ground_truth/" in s or "/ground_truth" in s
            if pathlike or (strict and "ground_truth" in s):
                hits.append(f"{p.relative_to(PKG)}:{line} {s[:60]!r}")
    assert not hits, "\n".join(hits)


def test_resolver_catches_a_relative_scorer_import():
    node = ast.parse("from ..eval.fourclass import read_label").body[0]
    assert _resolve(node, PKG / "trace" / "x.py") == "l5.eval.fourclass"
    node = ast.parse("from . import verify").body[0]
    assert _resolve(node, PKG / "__init__.py") == "l5"
