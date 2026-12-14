"""Fetch model.svg and F1_scaled.png of CubiCasa5K training plans from the public archive by HTTP range
requests, without downloading the archive.

Archive: Zenodo record 2613548, cubicasa5k.zip, 5,469,495,706 bytes (CC BY-NC-SA 4.0). Two selections:
- sample (default): the ids of train.txt, sorted, then random.Random(20261027).sample(ids, 1000); the draw order
  is kept (its first 50 ids are the validation slice of build_dataset.py). Writes sample_ids.txt.
- rest (--rest-after <sample_ids.txt>): every train.txt id that is not in the given id list, in sorted order, so
  that the stored sample and the rest together are the whole training split. With --have-dir, every id of the
  given list must already have both files in that folder (the stored fetch), so "not in the list" equals "not
  fetched yet". Writes rest_ids.txt.
Each entry is read from its local header, inflated, and checked against the CRC-32 and size of its
central-directory record before it is written to <out>/<plan folder>/<file> (through a .part file, so a file that
exists is complete). Test and validation ids and the 12 development scans can never be selected (the selection
comes from train.txt only; the script asserts the disjointness).

Disk rule: free space must stay at or above --floor-gb (decimal GB). The script estimates the need from the
central directory and stops before writing when the floor would be crossed, and it checks the free space again
before every file it writes; when the floor is reached it stops taking new entries and exits with code 3.
Resume: a second start skips every file that exists; fetch_log.json is rewritten every --checkpoint entries.

  python -I fetch_train_entries.py --train-list <train.txt> --test-list <test.txt>
      --val-list <val.txt> --split-ids <data/split_ids.json> --out <data/cubicasa5k_train_1000>
      --meta <data/finetune>
  rest of the split:  ... --rest-after data/finetune/sample_ids.txt --have-dir data/cubicasa5k_train_1000
      --out data/cubicasa5k_train_rest --meta data/finetune_full --threads 2 --floor-gb 25
Writes the plans to --out, and the id list plus fetch_log.json (entry, sizes, CRC-32, status) to --meta.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zipranges import archive_size_http, central_directory, fetch_entry, http_reader  # noqa: E402

URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
SIZE = 5_469_495_706
SEED = 20261027
FILES = ("model.svg", "F1_scaled.png")
PREFIX = "cubicasa5k"


class DiskFloor(Exception):
    """Free space reached the floor; no further file is written."""


def read_ids(path: str) -> list[str]:
    return [l.strip() for l in open(path) if l.strip()]


def draw(train_ids: list[str], n: int, seed: int = SEED) -> list[str]:
    """The sample in draw order: random.Random(seed).sample(sorted(ids), n)."""
    return random.Random(seed).sample(sorted(train_ids), n)


def plan_key(pid: str) -> str:
    return pid.strip().strip("/").replace("/", "_")


def rest_ids(train_ids: list[str], have: list[str]) -> list[str]:
    """Every training id whose key is not among the keys of `have`, sorted; `have` must lie inside train.txt."""
    have_keys = {plan_key(p) for p in have}
    train_keys = {plan_key(p) for p in train_ids}
    assert have_keys <= train_keys, "an id of the fetched list is not in train.txt"
    return sorted(p for p in train_ids if plan_key(p) not in have_keys)


def missing_files(root: Path, ids: list[str]) -> list[str]:
    """Ids of `ids` that lack one of FILES under root."""
    return [p for p in ids if not all((root / p.strip().strip("/") / f).exists() for f in FILES)]


def wanted_names(sample: list[str]) -> dict[str, str]:
    """Archive entry name -> relative output path, for the two files of every selected plan."""
    out = {}
    for pid in sample:
        rel = pid.strip().strip("/")
        for f in FILES:
            out[f"{PREFIX}/{rel}/{f}"] = f"{rel}/{f}"
    return out


def free_bytes(path: str) -> int:
    return shutil.disk_usage(path).free


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-list", required=True)
    ap.add_argument("--test-list", required=True)
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--split-ids", required=True, help="data/split_ids.json (development scans)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--rest-after", default=None,
                    help="id list already fetched; select every other train.txt id (rest of the split)")
    ap.add_argument("--have-dir", default=None, help="with --rest-after: folder that must hold both files of every id")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--floor-gb", type=float, default=30.0)
    ap.add_argument("--checkpoint", type=int, default=50, help="rewrite fetch_log.json every N entries")
    ap.add_argument("--list-only", action="store_true", help="read the central directory, report the need, write nothing")
    a = ap.parse_args()

    train, test, val = read_ids(a.train_list), read_ids(a.test_list), read_ids(a.val_list)
    dev = json.load(open(a.split_ids))["scanned_plans"]["development_tuning"]
    if a.rest_after:
        have = read_ids(a.rest_after)
        if a.have_dir:
            absent = missing_files(Path(a.have_dir), have)
            assert not absent, f"{len(absent)} ids of {a.rest_after} lack files in {a.have_dir}: {absent[:3]}"
        sample, ids_name = rest_ids(train, have), "rest_ids.txt"
        assert not {plan_key(p) for p in sample} & {plan_key(p) for p in have}
        assert len(sample) + len(have) == len({plan_key(p) for p in train}), "rest and fetched list do not cover train.txt"
    else:
        sample, ids_name = draw(train, a.n), "sample_ids.txt"
    keys = {plan_key(p) for p in sample}
    assert not keys & {plan_key(p) for p in test + val}, "selection overlaps test or val"
    assert not keys & set(dev), "selection overlaps the development scans"
    out, meta = Path(a.out), Path(a.meta)
    meta.mkdir(parents=True, exist_ok=True)
    if not a.list_only:
        (meta / ids_name).write_text("\n".join(sample) + "\n")

    size = archive_size_http(a.url)
    if size != SIZE:
        print(f"archive size {size} != {SIZE}; stop", file=sys.stderr)
        return 2
    read = http_reader(a.url)
    t0 = time.time()
    entries = {e.name: e for e in central_directory(read, size)}
    want = wanted_names(sample)
    missing = sorted(set(want) - set(entries))
    pending = [entries[n] for n in want if n in entries and not (out / want[n]).exists()]
    need = sum(e.usize for e in pending)
    free0 = free_bytes(str(meta))
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} central directory: {len(entries)} entries in {time.time() - t0:.1f} s; "
          f"plans {len(sample)}, wanted {len(want)}, missing {len(missing)}, to fetch {len(pending)} "
          f"({need / 1e9:.3f} GB inflated, {sum(e.csize for e in pending) / 1e9:.3f} GB compressed); "
          f"free {free0 / 1e9:.2f} GB, floor {a.floor_gb} GB", flush=True)
    if a.list_only:
        return 0
    if free0 - need < a.floor_gb * 1e9:
        print(f"free disk would fall to {(free0 - need) / 1e9:.2f} GB, below the {a.floor_gb} GB floor; stop",
              file=sys.stderr)
        return 3

    log, n_ok = [], 0
    old = meta / "fetch_log.json"
    if old.exists():   # a resumed fetch keeps the records of the entries fetched before
        log = [r for r in json.load(open(old))["entries"]
               if r["status"] == "ok" and r["entry"] in want and (out / want[r["entry"]]).exists()]
    stop = threading.Event()
    lock = threading.Lock()

    def summary(done: bool, n_skipped: int) -> dict:
        free1 = free_bytes(str(meta))
        return {"url": a.url, "archive_size": size, "seed": SEED, "selection": "rest" if a.rest_after else "sample",
                "rest_after": a.rest_after, "n_plans": len(sample), "wanted": len(want),
                "missing_in_archive": missing, "fetched_ok": n_ok, "failed": sum(r["status"] != "ok" for r in log),
                "skipped_after_floor": n_skipped, "ok_total": sum(r["status"] == "ok" for r in log),
                "already_present": len(want) - len(missing) - len(pending), "inflated_bytes": need,
                "free_before_gb": round(free0 / 1e9, 3), "free_after_gb": round(free1 / 1e9, 3),
                "floor_gb": a.floor_gb, "complete": done, "stopped_at_floor": stop.is_set(),
                "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "entries": sorted(log, key=lambda r: r["entry"])}

    def write_log(done: bool, n_skipped: int) -> None:
        tmp = meta / "fetch_log.json.part"
        tmp.write_text(json.dumps(summary(done, n_skipped), indent=1))
        os.replace(tmp, meta / "fetch_log.json")

    def one(e):
        if stop.is_set():
            return None
        data = fetch_entry(read, e)
        with lock:
            if free_bytes(str(meta)) - len(data) < a.floor_gb * 1e9:
                stop.set()
                raise DiskFloor(f"free space below the {a.floor_gb} GB floor")
            p = out / want[e.name]
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        return {"entry": e.name, "csize": e.csize, "usize": e.usize, "crc32": f"{e.crc:08x}", "status": "ok"}

    n_skipped = 0
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(one, e): e for e in pending}
        for i, f in enumerate(as_completed(futs), 1):
            e = futs[f]
            try:
                r = f.result()
                if r is None:
                    n_skipped += 1
                else:
                    log.append(r)
                    n_ok += 1
            except DiskFloor as err:
                n_skipped += 1
                print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {err}; no further entry is written", flush=True)
            except Exception as err:
                log.append({"entry": e.name, "status": f"failed: {type(err).__name__}: {err}"[:300]})
            if i % a.checkpoint == 0:
                write_log(False, n_skipped)
            if i % 100 == 0:
                el = time.time() - t0
                eta = el / i * (len(pending) - i)
                print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {i}/{len(pending)} done ({n_ok} ok), {el:.0f} s, "
                      f"about {eta / 3600:.1f} h left, free {free_bytes(str(meta)) / 1e9:.2f} GB", flush=True)
    write_log(True, n_skipped)
    s = summary(True, n_skipped)
    print({k: v for k, v in s.items() if k != "entries"}, flush=True)
    if stop.is_set():
        return 3
    return 0 if n_ok == len(pending) and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
