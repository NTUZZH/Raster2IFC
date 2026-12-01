"""The run configuration dump: runs/<run>/config.json."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

from ..paths import PACKAGE_DIR, PROJECT_ROOT

PACKAGES = ("numpy", "shapely", "pillow", "opencv-python", "scipy", "openai", "anthropic", "jsonschema", "ifcopenshell")


def git_commit(root: Path = PROJECT_ROOT) -> str | None:
    """The commit id of the repository holding the package, read from .git without running git."""
    g = root / ".git"
    try:
        head = (g / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1].strip()
        f = g / ref
        if f.exists():
            return f.read_text().strip()
        packed = g / "packed-refs"
        for line in packed.read_text().splitlines() if packed.exists() else []:
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    except OSError:
        return None
    return None


def file_sha1(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def params_hashes(package_dir: Path = PACKAGE_DIR) -> dict:
    """SHA-1 of every module parameter file l5/<module>/params.json, keyed by module name."""
    return {p.parent.name: file_sha1(p) for p in sorted(package_dir.glob("*/params.json"))}


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def config_dump(run_dir: str | Path, fields: dict | None = None) -> dict:
    """Write runs/<run>/config.json: the given fields (model id, prompt hashes, reasoning, image sizes,
    canvas version, ...) plus the parameter-file hashes, the package commit, library versions, the
    command line and the time. An existing file is merged (new keys win) so later commands can add to it."""
    path = Path(run_dir) / "config.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    cfg = {**old, **(fields or {}), "params_sha1": params_hashes(), "package_commit": git_commit(),
           "versions": _versions(), "argv": sys.argv, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    return cfg
