"""Training and validation conversations for the LoRA fine-tune, from the records of make_records.py.

Each conversation is one call of the pipeline as the local arm sends it: a user turn with the image followed by
the filled prompt text (adapter order: images first, then the text), and the assistant turn with the reply. The
chat template is applied later with enable_thinking=False, so the assistant text follows the empty think block
'<think>\\n\\n</think>\\n\\n' exactly as at inference. The image is not stored: `image` names the sheet and the
pipeline operations that re-create the sent image (crop window, resize with LANCZOS, paste at the top-left of a
white 1,000 x 1,000 canvas).

Split: the first --n-val ids of sample_ids.txt (draw order) are the validation slice, the rest train. Every id
must come from train.txt and none may be a test id, a val id or one of the 12 development scans (asserted).
Tasks: 'trace' (always) and 'detect' (default on): the adapter answers every call of the unchanged pipeline,
and the detect reply sets the scale and room-label sentences of the trace prompt.

Whole training split: --ids and --records may be repeated; the id lists are joined in the given order (the stored
sample first, so its first 50 ids stay the validation slice) and the record files are read together. Optional
checks, each fatal: --eval-manifest (repeatable) names evaluation manifests whose plan ids must all be test-split
ids and outside the selection; --stored-train names a train.jsonl whose plans must all be in the new training
set; --val-sha256 is the SHA-256 the written val.jsonl must have.

  python -I build_dataset.py --records <records.jsonl> --ids <sample_ids.txt> --train-list <train.txt>
      --test-list <test.txt> --val-list <val.txt> --split-ids <split_ids.json> --out <data/finetune>
      [--tokenizer $RASTER2IFC_MODELS/Qwen3.5-9B]   (token statistics; needs transformers)
Writes train.jsonl, val.jsonl and dataset_stats.json to --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

CANVAS_SIDE = 1000


def key_of(pid: str) -> str:
    return pid.strip().strip("/").replace("/", "_")


def conversation(rec: dict, task: str) -> dict:
    part = rec[task]
    return {"id": f"{rec['key']}:{task}", "task": task, "plan_id": rec["plan_id"],
            "image": {"path": rec["sheet"], **part["image"]},
            "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": part["prompt"]}]},
                         {"role": "assistant", "content": [{"type": "text", "text": part["reply"]}]}]}


def split_ids(ids: list[str], n_val: int) -> tuple[list[str], list[str]]:
    return ids[n_val:], ids[:n_val]


def check_disjoint(ids: list[str], train: list[str], forbidden: set[str]) -> None:
    keys = {key_of(p) for p in ids}
    assert keys <= {key_of(p) for p in train}, "an id is not in train.txt"
    bad = keys & forbidden
    assert not bad, f"forbidden ids in the sample: {sorted(bad)[:5]}"


def check_eval_disjoint(eval_ids: list[str], test: list[str], selected: list[str]) -> None:
    """Every evaluation plan is a test-split plan, and none is selected for training or validation."""
    test_keys = {key_of(p) for p in test}
    not_test = sorted(set(eval_ids) - test_keys)
    assert not not_test, f"evaluation plans outside test.txt: {not_test[:5]}"
    bad = set(eval_ids) & {key_of(p) for p in selected}
    assert not bad, f"evaluation plans in the selection: {sorted(bad)[:5]}"


def check_superset(stored_train: list[str], train_ids: list[str]) -> None:
    """Every plan of the stored training set is in the new training set."""
    lost = sorted(set(stored_train) - set(train_ids))
    assert not lost, f"{len(lost)} stored training plans are not in the new training set: {lost[:5]}"


def manifest_ids(path: str) -> list[str]:
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.strip()]
    return [r[0] for r in rows if r[0] != "plan_id"]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def token_stats(rows: list[dict], tokenizer_path: str) -> dict:
    """Prompt, image and reply token counts with the model's own processor and chat template (thinking off)."""
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(tokenizer_path)
    sides = {r["image"].get("pad", CANVAS_SIDE) for r in rows} or {CANVAS_SIDE}
    assert len(sides) == 1, f"conversations with different canvas sizes: {sorted(sides)}"
    side = int(sides.pop())
    img = Image.new("RGB", (side, side), (255, 255, 255))
    grid = proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0]
    n_img = int(grid.prod()) // (proc.image_processor.merge_size ** 2)
    tok = proc.tokenizer
    per = {}
    for r in rows:
        user = [r["messages"][0]]
        text = proc.apply_chat_template(user, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n_prompt = len(tok(text, add_special_tokens=False)["input_ids"]) - 1 + n_img   # one pad token -> n_img
        n_reply = len(tok(r["messages"][1]["content"][0]["text"] + "<|im_end|>", add_special_tokens=False)["input_ids"])
        per.setdefault(r["task"], []).append((n_prompt, n_reply))
    out = {"image_tokens": n_img, "image_grid_thw": [int(v) for v in grid]}
    for task, v in per.items():
        a = np.array(v)
        tot = a.sum(1)
        out[task] = {"n": len(v), "prompt_mean": round(float(a[:, 0].mean()), 1), "prompt_max": int(a[:, 0].max()),
                     "reply_mean": round(float(a[:, 1].mean()), 1), "reply_median": int(np.median(a[:, 1])),
                     "reply_p95": int(np.quantile(a[:, 1], 0.95)), "reply_max": int(a[:, 1].max()),
                     "total_mean": round(float(tot.mean()), 1), "total_max": int(tot.max()),
                     "total_tokens": int(tot.sum()), "reply_tokens": int(a[:, 1].sum())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, action="append", help="repeatable; files read together")
    ap.add_argument("--ids", required=True, action="append", help="repeatable; lists joined in the given order")
    ap.add_argument("--train-list", required=True)
    ap.add_argument("--test-list", required=True)
    ap.add_argument("--val-list", required=True)
    ap.add_argument("--split-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--tasks", default="trace,detect")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--eval-manifest", action="append", default=[],
                    help="evaluation manifest: its plans must be test-split plans outside the selection (repeatable)")
    ap.add_argument("--stored-train", default=None, help="train.jsonl whose plans must all be in the new training set")
    ap.add_argument("--val-sha256", default=None, help="SHA-256 the written val.jsonl must have")
    a = ap.parse_args()
    read = lambda p: [l.strip() for l in open(p) if l.strip()]  # noqa: E731
    ids = [p for f in a.ids for p in read(f)]
    assert len({key_of(p) for p in ids}) == len(ids), "an id occurs twice in the id lists"
    forbidden = {key_of(p) for p in read(a.test_list) + read(a.val_list)}
    forbidden |= set(json.load(open(a.split_ids))["scanned_plans"]["development_tuning"])
    check_disjoint(ids, read(a.train_list), forbidden)
    tr_ids, va_ids = split_ids(ids, a.n_val)
    checks = {}
    for m in a.eval_manifest:
        mid = manifest_ids(m)
        check_eval_disjoint(mid, read(a.test_list), ids)
        checks[Path(m).name] = {"plans": len(mid), "all_test_split": True, "in_selection": 0}
    if a.stored_train:
        stored = sorted({json.loads(l)["plan_id"] for l in open(a.stored_train) if l.strip()})
        check_superset(stored, tr_ids)
        checks["stored_train_plans_in_new_train"] = len(stored)
    recs = {}
    for path in a.records:
        for line in open(path):
            r = json.loads(line)
            assert r["plan_id"] not in recs, f"plan {r['plan_id']} has two records"
            recs[r["plan_id"]] = r
    tasks = [t for t in a.tasks.split(",") if t]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"tasks": tasks, "n_val_plans": len(va_ids), "n_train_plans": len(tr_ids)}
    if len(a.ids) > 1 or len(a.records) > 1 or checks:
        stats.update(ids_files=a.ids, records_files=a.records, checks=checks)
    rows_all = {}
    for name, sel in (("train", tr_ids), ("val", va_ids)):
        rows = [conversation(recs[p], t) for p in sel if p in recs for t in tasks]
        rows_all[name] = rows
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {"conversations": len(rows), "plans_with_record": sum(p in recs for p in sel),
                       "plans_without_record": [p for p in sel if p not in recs]}
    if a.val_sha256:
        got = sha256(out / "val.jsonl")
        assert got == a.val_sha256, f"val.jsonl SHA-256 {got} != {a.val_sha256}"
        stats["val_sha256"] = got
    if a.tokenizer:
        stats["tokens_train"] = token_stats(rows_all["train"], a.tokenizer)
        stats["tokens_val"] = token_stats(rows_all["val"], a.tokenizer)
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
