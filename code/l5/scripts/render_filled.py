"""Solid-filled counterparts of rendered drawings: the test generator of the solid-filled wall convention.

For every (building, storey, tier, scale) of the listed drawings, the storey is drawn once by the benchmark renderer
with the filled styles (code/renderer/render_filled.py) in style <tier>fill (tier0fill or tier1fill: every cut,
non-curtain wall polygon filled solid black without outline lines; everything else as tier0 or tier1), with the
arguments of the benchmark writer
(l5.render.sheet.render_sheet: --ifc --storey --out --style --threads --scale). Each noise level of the original
drawing is then applied to that clean render with the seed stored in the original noise.json, through the
benchmark's own writer l5.render.benchmark.write_noised_sheet (same noise parameters). The filled drawing therefore
shares the frame, the noise and the reference geometry (gt/) of its original; only the drawn walls differ.

Inputs
  --manifest   a manifest of rendered drawings (data/manifest_r2_full462.tsv for the test drawings,
               data/manifest_h1_rendered.tsv for the holdout drawings); its image paths name building, storey, tier,
               scale and noise level, and its root folder (data/rendered or data/rendered_holdout) is --orig-root
  --orig-root  the folder of the original drawings (default: derived from the manifest's image paths)
  source IFC files: the ifc_path of each building in data/rendered_manifest.json and data/rendered_manifest_h1.json,
               resolved against --ifc-root (default: the repository root); --ifc BUILDING=PATH gives the file of a
               building that the manifests do not list or overrides one. The sources of the files are in
               data/benchmark_sources.json and data/holdout_sources.json, and each render.json of the original
               drawings records the SHA-1 of its IFC file.
Outputs (under --out)
  <building>/storey_<i>/<tier>fill/<scale>/<noise>/{sheet.png|sheet.jpg, map.json, noise.json, render.json}
  manifest_filled.tsv   the rows of --manifest with the image replaced by the filled drawing (the gt_dir of the
                        original is kept: the reference geometry is the same)
  frames.jsonl          per render the frame checks against the original: frame keys, noise seed and parameters,
                        affine, rotation, every primitive except the drawn lines of the filled walls; status ok or
                        check_failed
--control renders the original style (tier0/tier1) with render.py instead and checks that it reproduces the stored
sheets byte for byte.

  python code/l5/scripts/render_filled.py --manifest data/manifest_r2_full462.tsv --out data/rendered_filled \
      --ifc-root <folder with the source IFC files> [--workers 2] [--plans <ids.txt>]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "code" / "l5"
sys.path.insert(0, str(CODE))
from l5.render.benchmark import sha1_file, write_noised_sheet  # noqa: E402
from l5.render.noise import derive_seed, load_params  # noqa: E402
from l5.render.sheet import plan_fit  # noqa: E402

RENDERER = ROOT / "code" / "renderer" / "render.py"
RENDERER_FILLED = ROOT / "code" / "renderer" / "render_filled.py"
PY = sys.executable
SHEET_KEYS = ("rotation_deg", "scale_denominator", "origin_xy_m", "px_per_m", "model_to_px", "px_to_model",
              "image_size_px", "storey_globalid", "storey_index", "cut_z_m", "dpi")
FILLED_PARTS = ("cut", "cut_fallback")
MANIFESTS = ("data/rendered_manifest.json", "data/rendered_manifest_h1.json")


def ifc_paths(ifc_root: Path, overrides: list[str]) -> dict:
    """{building id: IFC path} from the rendered-set manifests, relative paths resolved against `ifc_root`."""
    out = {}
    for rel in MANIFESTS:
        p = ROOT / rel
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        blds = m.get("buildings") or [b for split in ("development", "test", "excluded") for b in m.get(split, [])]
        for b in blds:
            q = Path(b["ifc_path"])
            out[b["id"]] = str(q if q.is_absolute() else ifc_root / q)
    for o in overrides or []:
        k, _, v = o.partition("=")
        out[k] = v
    return out


def read_manifest(path: Path, plans: set | None) -> tuple[list[str], list[list[str]]]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head, rows = lines[0].split("\t"), [ln.split("\t") for ln in lines[1:]]
    if plans is not None:
        rows = [r for r in rows if r[0] in plans]
    return head, rows


def parts_of(image: Path, orig_root: Path) -> tuple[str, int, str, int, str, str]:
    """(building, storey index, tier, scale, noise, file name) of an original drawing path."""
    b, st, tier, scale, noise, fn = image.relative_to(orig_root).parts
    return b, int(st.split("_")[1]), tier, int(scale), noise, fn


def compare_prims(pa: list, pb: list, filled: bool) -> dict:
    """Primitive-by-primitive comparison: every key equal except drawn_lines_px of the filled wall polygons."""
    res = {"n_a": len(pa), "n_b": len(pb), "n_other_diff": 0, "n_drawn_diff": 0, "n_filled_walls": 0,
           "n_drawn_diff_unexpected": 0, "examples": []}
    if len(pa) != len(pb):
        res["examples"].append("count differs")
        res["n_other_diff"] = abs(len(pa) - len(pb))
        return res
    for a, b in zip(pa, pb):
        ka = {k: v for k, v in a.items() if k != "drawn_lines_px"}
        kb = {k: v for k, v in b.items() if k != "drawn_lines_px"}
        if ka != kb:
            res["n_other_diff"] += 1
            if len(res["examples"]) < 5:
                res["examples"].append([a.get("id"), a.get("kind"), sorted(k for k in set(ka) | set(kb)
                                                                           if ka.get(k) != kb.get(k))])
        is_fw = filled and a.get("kind") == "wall_outline" and a.get("part") in FILLED_PARTS
        if is_fw:
            res["n_filled_walls"] += 1
            if b.get("drawn_lines_px"):
                res["n_drawn_diff_unexpected"] += 1     # a filled wall has no drawn lines
        if a.get("drawn_lines_px") != b.get("drawn_lines_px"):
            res["n_drawn_diff"] += 1
            if not is_fw:
                res["n_drawn_diff_unexpected"] += 1
    return res


def check(b, st, tier, scale, noises, odir: Path, sdir: Path, control: bool) -> dict:
    """Frame and primitive checks of the new drawing against the original, per noise level."""
    out = {"status": "ok", "noise_checks": {}}
    params, psha = load_params()
    fit_orig = plan_fit(json.loads((odir / "clean" / "map.json").read_text()))
    for n in noises:
        om = json.loads((odir / n / "map.json").read_text())
        fm = json.loads((sdir / n / "map.json").read_text())
        on = json.loads((odir / n / "noise.json").read_text())
        fn = json.loads((sdir / n / "noise.json").read_text())
        fr = json.loads((sdir / n / "render.json").read_text())
        orr = json.loads((odir / n / "render.json").read_text())
        c = {"frame_keys_differ": [k for k in SHEET_KEYS if om["sheet"].get(k) != fm["sheet"].get(k)],
             "seed_equal": on["seed"] == fn["seed"],
             "seed_is_benchmark_derivation": on["seed"] == derive_seed(0, b, st, tier, scale, n),
             "params_sha1_equal": on["params_sha1"] == fn["params_sha1"] == psha,
             "affine_equal": on["affine_px"] == fn["affine_px"],
             "rotation_equal": on["drawn"].get("rotation_deg") == fn["drawn"].get("rotation_deg"),
             "sheet_file_equal": fr["sheet_file"] == orr.get("sheet_file", "sheet.png"),
             "prims": compare_prims(om["primitives"], fm["primitives"], not control),
             "stats_equal": (orr.get("renderer") or {}).get("stats") == (fr.get("renderer") or {}).get("stats"),
             "fit_equal": fit_orig == (fr.get("renderer") or {}).get("fit")}
        if control:
            c["sheet_sha1_equal"] = sha1_file(odir / n / fr["sheet_file"]) == sha1_file(sdir / n / fr["sheet_file"])
        ok = (not c["frame_keys_differ"] and c["seed_equal"] and c["params_sha1_equal"] and c["affine_equal"]
              and c["rotation_equal"] and c["sheet_file_equal"] and c["prims"]["n_other_diff"] == 0
              and c["prims"]["n_drawn_diff_unexpected"] == 0 and c["stats_equal"] and c["fit_equal"])
        if control:
            ok = ok and c["sheet_sha1_equal"] and c["prims"]["n_drawn_diff"] == 0
        c["ok"] = bool(ok)
        out["noise_checks"][n] = c
        if not ok:
            out["status"] = "check_failed"
    return out


def one(job: dict) -> dict:
    """Render one (building, storey, tier, scale) filled, write every noise level, check the frames."""
    import cv2
    cv2.setNumThreads(1)
    b, st, tier, scale = job["key"]
    noises = job["noises"]
    style = tier if job["control"] else tier + "fill"
    odir = Path(job["orig_root"]) / b / f"storey_{st}" / tier / str(scale)
    sdir = Path(job["out"]) / b / f"storey_{st}" / style / str(scale)
    rec = {"building": b, "storey_index": st, "tier": tier, "style": style, "scale": scale, "noises": noises}
    tmp = sdir / "_clean"
    t0 = time.time()
    if not all((sdir / n / "render.json").exists() for n in noises):
        if tmp.exists():
            shutil.rmtree(tmp)
        env = dict(os.environ, OMP_NUM_THREADS=str(job["threads"]), MKL_NUM_THREADS=str(job["threads"]),
                   OPENBLAS_NUM_THREADS=str(job["threads"]))
        rend = RENDERER if job["control"] else RENDERER_FILLED
        cmd = [PY, str(rend), "--ifc", job["ifc"], "--storey", str(st), "--out", str(tmp), "--style", style,
               "--threads", str(job["threads"]), "--scale", str(scale)]
        r = subprocess.run(cmd, cwd=str(RENDERER.parent), env=env, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            rec.update(status="render_error", stderr=r.stderr[-800:])
            return rec
        summ = json.loads([ln for ln in r.stdout.splitlines() if ln.strip()][-1])
        clean_map = json.loads((tmp / "map.json").read_text())
        summ["scale_denominator"] = int(clean_map["sheet"]["scale_denominator"])
        summ["fit"] = plan_fit(clean_map)
        gray = cv2.imread(str(tmp / "sheet.png"), cv2.IMREAD_GRAYSCALE)
        orr = json.loads((odir / "clean" / "render.json").read_text())
        rr = {"building": b, "storey_index": st, "tier": style, "scale": scale,
              "storey_name": clean_map["sheet"]["storey"], "storey_globalid": clean_map["sheet"].get("storey_globalid"),
              "licence": orr.get("licence"), "source": orr.get("source"), "split": orr.get("split"),
              "ifc_name": Path(job["ifc"]).name, "ifc_sha1": orr.get("ifc_sha1"),
              "renderer_sha1": sha1_file(RENDERER), "renderer_filled_sha1": sha1_file(RENDERER_FILLED),
              "clean_sheet_sha1": sha1_file(tmp / "sheet.png"),
              "clean_map_sha1": sha1_file(tmp / "map.json"), "renderer": {k: v for k, v in summ.items() if k != "out"},
              "source_tier": tier, "gt_dir_reused_from": str(odir.relative_to(job["orig_root"]))}
        params, psha = load_params()
        for n in noises:
            seed = int(json.loads((odir / n / "noise.json").read_text())["seed"])
            write_noised_sheet(gray, clean_map, rr, n, seed, sdir / n, params, psha)
        shutil.rmtree(tmp, ignore_errors=True)
    rec["seconds"] = round(time.time() - t0, 1)
    rec.update(check(b, st, tier, scale, noises, odir, sdir, job["control"]))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="manifest of the original rendered drawings")
    ap.add_argument("--out", required=True, help="output folder of the filled drawings")
    ap.add_argument("--orig-root", default=None, help="folder of the original drawings (default: from the manifest)")
    ap.add_argument("--ifc-root", default=str(ROOT), help="folder against which relative IFC paths are resolved")
    ap.add_argument("--ifc", action="append", default=[], metavar="BUILDING=PATH", help="IFC file of one building")
    ap.add_argument("--plans", default=None, help="file of plan ids: only these rows of the manifest")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--control", action="store_true", help="render the original style and compare byte for byte")
    a = ap.parse_args(argv)
    plans = set(Path(a.plans).read_text().split()) if a.plans else None
    head, rows = read_manifest(Path(a.manifest), plans)
    ii = head.index("image")
    imgs = [Path(r[ii]) if Path(r[ii]).is_absolute() else ROOT / r[ii] for r in rows]
    orig_root = Path(a.orig_root) if a.orig_root else imgs[0].parents[5]
    paths = ifc_paths(Path(a.ifc_root), a.ifc)
    groups: dict = {}
    for img in imgs:
        b, st, tier, scale, noise, _ = parts_of(img, orig_root)
        groups.setdefault((b, st, tier, scale), []).append(noise)
    missing = sorted({k[0] for k in groups if not Path(paths.get(k[0], "")).is_file()})
    if missing:
        sys.exit(f"source IFC file not found for {missing}: place them under --ifc-root or give --ifc BUILDING=PATH")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{"key": k, "noises": sorted(set(v)), "ifc": paths[k[0]], "out": str(out), "threads": a.threads,
             "control": a.control, "orig_root": str(orig_root)} for k, v in sorted(groups.items())]
    n_ok = n_bad = 0
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex, open(out / "frames.jsonl", "a") as lf:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001  one render's failure must not stop the others
                r = {"key": list(futs[f]["key"]), "status": "worker_error", "error": repr(e)[:800]}
            lf.write(json.dumps(r) + "\n")
            lf.flush()
            n_ok += r.get("status") == "ok"
            n_bad += r.get("status") != "ok"
            print(f"{r.get('building')} s{r.get('storey_index')} {r.get('style')} 1:{r.get('scale')} {r.get('status')} "
                  f"[{n_ok} ok, {n_bad} not ok of {len(jobs)}]", flush=True)
    if not a.control:
        lines = ["\t".join(head)]
        for r, img in zip(rows, imgs):
            b, st, tier, scale, noise, fn = parts_of(img, orig_root)
            new = out / b / f"storey_{st}" / f"{tier}fill" / str(scale) / noise
            fname = json.loads((new / "render.json").read_text())["sheet_file"] if (new / "render.json").exists() else fn
            lines.append("\t".join(r[:ii] + [str(new / fname)] + r[ii + 1:]))
        (out / "manifest_filled.tsv").write_text("\n".join(lines) + "\n")
    print(json.dumps({"renders": len(jobs), "ok": n_ok, "not_ok": n_bad}))
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
