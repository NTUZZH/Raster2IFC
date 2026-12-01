"""cli.py reverify: rebuilds a stored verification report from the final state with the current verifier,
keeps the first stored report as report_v1.json and writes nothing else."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from l5.paths import RUNS_DIR  # noqa: E402
from l5.verify import load_params  # noqa: E402


def _copy_sheet(src: Path, dst: Path, key: str) -> None:
    for sub in ("state", "verify", "raw", "ifc", "summary"):
        p = src / sub / key
        if p.is_dir():
            shutil.copytree(p, dst / sub / key)
    s = src / "summary" / f"{key}.json"
    if s.exists():
        (dst / "summary").mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, dst / "summary" / s.name)
    shutil.copy2(src / "config.json", dst / "config.json")


def _tree(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha1(p.read_bytes()).hexdigest() for p in d.rglob("*") if p.is_file()}


@pytest.mark.parametrize("run", ["p1_scans_openai", "p1_rendered_openai"])
def test_reverify_one_sheet(tmp_path, run):
    src = RUNS_DIR / run
    if not (src / "state").is_dir():
        pytest.skip("run absent")
    key = sorted(p.name for p in (src / "state").iterdir())[0]
    dst = tmp_path / run
    _copy_sheet(src, dst, key)
    rp = dst / "verify" / key / "report.json"
    v1 = dst / "verify" / key / "report_v1.json"
    if v1.exists():                           # the run was re-verified already: start from its first report
        shutil.copy2(v1, rp)
        v1.unlink()
    first = rp.read_bytes()
    before = _tree(dst)
    assert cli.main(["reverify", "--run", run, "--runs-root", str(tmp_path), "--workers", "1"]) == 0
    after = _tree(dst)
    changed = {k for k in after if before.get(k) != after[k]}
    assert changed == {f"verify/{key}/report.json", f"verify/{key}/report_v1.json"}
    assert (dst / "verify" / key / "report_v1.json").read_bytes() == first
    rep = json.loads(rp.read_text())
    assert rep["thresholds_sha1"] == load_params()["_sha1"]
    assert cli.main(["reverify", "--run", run, "--runs-root", str(tmp_path), "--workers", "1"]) == 0
    assert (dst / "verify" / key / "report_v1.json").read_bytes() == first       # kept from the first time
    assert rp.read_bytes() == json.dumps(rep, ensure_ascii=False, indent=1).encode()   # deterministic
