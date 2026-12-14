"""LoRA fine-tune of Qwen3.5-9B on the trace (and detect) conversations of build_dataset.py.

Model: Qwen/Qwen3.5-9B at the revision of model_specs.py, in $RASTER2IFC_MODELS/Qwen3.5-9B
(Qwen3_5ForConditionalGeneration), transformers 5.15.1 (the version
whose Qwen3VLProcessor the served model uses), peft. LoRA on the language model only: the full-attention
projections q/k/v/o, the output projection of the linear-attention (gated delta) layers, and the MLP
gate/up/down projections of all 32 layers. Every base weight is frozen, the vision tower included. These module
names are the ones vLLM accepts for this architecture (its LoRA loader expects the suffixes of linear layers of
the language model); the fused input projections of the linear-attention layers are left out (--gdn-in-proj adds
them) because vLLM packs them into one layer of four slices.

Sequence: the user turn rendered by the chat template with add_generation_prompt=True and enable_thinking=False
(identical to the served prompt), then the reply and '<|im_end|>'. Loss on the reply tokens and '<|im_end|>' only.
The image is re-created with the pipeline's operations (crop, LANCZOS resize, paste on a white 1,000 px square).
Batching by token count: micro-batches of one conversation (no padding through the linear-attention layers),
gradients accumulated until a step holds --tokens-per-step tokens; the loss is the mean over the reply tokens of
the step. AdamW, linear warm-up then cosine decay, bf16 weights, gradient checkpointing.

  full run (GPU free):  python -I train_lora.py --train <train.jsonl> --val <val.jsonl> --out runs/finetune/<name>
  dry run (beside the server): python -I train_lora.py ... --dry-run   (4-bit base, two steps, 18 GB cap)
  memory probe (card to itself): python -I train_lora.py ... --dry-run --dry-bf16 --dry-max-len N --gpu-cap-gb C
                               (the bf16 base of the full run, two steps on the longest conversations up to N tokens)
  token statistics only:       python -I train_lora.py ... --lengths-only
  resolved configuration only: python -I train_lora.py ... --config-only <path>   (no GPU; --out is not created)
  parameter-count assert:      --expect-params N stops the run before the first step when the count differs
  another model:               --spec gemma4_12b | glm46v_flash (model_specs.py): the model's folder, chat template, end
                               token, adapter targets, processor settings and logit soft-capping (spec_train.py); the
                               default spec qwen35_9b runs the code above unchanged and keeps "spec" out of config.json
  memory fallback:             --ce-chunk N computes the loss N target positions at a time (default 1024; the same sum,
                               a smaller logits peak); --base-4bit trains on a 4-bit NF4 base (the dry run's
                               quantisation); both are recorded deviations, kept out of config.json when off
  second validation set:       --val-extra <jsonl> [--val-extra-every N] is evaluated for monitoring only, at the epoch
                               ends and every N steps (0: epoch ends only); it runs under no_grad in eval mode (dropout
                               off), draws no random numbers and changes no weight or optimiser state, so the
                               optimisation is that of the run without it; its lines in log.jsonl carry val_extra_* keys
Outputs in --out: config.json, lengths.json, log.jsonl (one line per step and per validation), adapter folders
epoch<k>/ (adapter_config.json + adapter_model.safetensors, 0.26 GB each) and final -> the last epoch, summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from images import sent_image  # noqa: E402
import model_specs  # noqa: E402

MODEL = str(model_specs.MODELS / "Qwen3.5-9B")
TARGET_BASE = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.out_proj|mlp\.(gate_proj|up_proj|down_proj))"
TARGET_GDN_IN = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(out_proj|in_proj_qkv|in_proj_z)|mlp\.(gate_proj|up_proj|down_proj))"
END = "<|im_end|>"
OUTSIDE_CONFIG = ("config_only", "expect_params", "dry_bf16")   # launcher checks, not training settings: kept out of config.json
LOGIT_CAP = None   # final logit soft-capping of the model's head (Gemma 4: 30.0); set from --spec, None for Qwen
CE_CHUNK = 1024    # target positions per chunk of the loss (--ce-chunk; the loss is the same sum for any chunk size)


# ------------------------------------------------------------------ data
def read_rows(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


class Encoder:
    """Turns a conversation row into input_ids, labels, pixel_values and image_grid_thw."""

    def __init__(self, processor):
        self.proc = processor
        self.tok = processor.tokenizer

    def prompt_text(self, row: dict) -> str:
        return self.proc.apply_chat_template([row["messages"][0]], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    def reply_ids(self, row: dict) -> list[int]:
        return self.tok(row["messages"][1]["content"][0]["text"] + END, add_special_tokens=False)["input_ids"]

    def __call__(self, row: dict) -> dict:
        img = sent_image(row["image"])
        p = self.proc(text=[self.prompt_text(row)], images=[img], return_tensors="pt")
        r = torch.tensor([self.reply_ids(row)], dtype=torch.long)
        ids = torch.cat([p["input_ids"], r], 1)
        labels = torch.cat([torch.full_like(p["input_ids"], -100), r], 1)
        out = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
               "pixel_values": p["pixel_values"], "image_grid_thw": p["image_grid_thw"]}
        if "mm_token_type_ids" in p:     # the image-token marks of M-RoPE; the reply holds text tokens only
            out["mm_token_type_ids"] = torch.cat([p["mm_token_type_ids"], torch.zeros_like(r)], 1)
        return out

    def lengths(self, row: dict, n_img: int) -> tuple[int, int]:
        """(total tokens, reply tokens) without building the image (every sent image is the same square)."""
        n_prompt = len(self.tok(self.prompt_text(row), add_special_tokens=False)["input_ids"]) - 1 + n_img
        n_reply = len(self.reply_ids(row))
        return n_prompt + n_reply, n_reply


def image_tokens(processor, side: int = 1000) -> int:
    g = processor.image_processor(images=[Image.new("RGB", (side, side), (255, 255, 255))],
                                  return_tensors="pt")["image_grid_thw"][0]
    return int(g.prod()) // (processor.image_processor.merge_size ** 2)


def make_steps(lengths: list[int], tokens_per_step: int, seed: int) -> list[list[int]]:
    """Shuffled indices grouped into steps of about `tokens_per_step` tokens (at least one conversation each)."""
    idx = list(range(len(lengths)))
    random.Random(seed).shuffle(idx)
    steps, cur, tot = [], [], 0
    for i in idx:
        if cur and tot + lengths[i] > tokens_per_step:
            steps.append(cur)
            cur, tot = [], 0
        cur.append(i)
        tot += lengths[i]
    if cur:
        steps.append(cur)
    return steps


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


# ------------------------------------------------------------------ model
def load_model(path: str, four_bit: bool, gdn_in_proj: bool, rank: int, alpha: int, dropout: float,
               target: str | None = None, skip: tuple = ("visual", "lm_head")):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True,
                                                       llm_int8_skip_modules=list(skip))
    model = AutoModelForImageTextToText.from_pretrained(path, **kw)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     target_modules=target or (TARGET_GDN_IN if gdn_in_proj else TARGET_BASE), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    return model


def _chunk_ce(h: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy((h @ w.t()).float(), t, reduction="sum")


def step_loss(model, batch: dict, device, chunk: int | None = None) -> tuple[torch.Tensor, int]:
    """Summed token cross-entropy of one conversation and its number of target tokens.

    The vocabulary has 248,320 entries, so full logits of a 16k-token sequence would need 16 GB in fp32. The
    loss is therefore computed only at the target positions, from the last hidden states, in chunks of `chunk`
    positions whose logits are recomputed in the backward pass (activation checkpointing of the head)."""
    from torch.utils.checkpoint import checkpoint
    b = {k: v.to(device) for k, v in batch.items()}
    labels = b.pop("labels")
    base = model.get_base_model()
    hid = base.model(**b, use_cache=False).last_hidden_state
    tgt = labels[:, 1:]
    m = tgt != -100
    h, t = hid[:, :-1][m], tgt[m]
    w = base.lm_head.weight
    loss = hid.new_zeros((), dtype=torch.float32)
    chunk = chunk or CE_CHUNK
    for i in range(0, h.size(0), chunk):
        if LOGIT_CAP is None:
            loss = loss + checkpoint(_chunk_ce, h[i:i + chunk], t[i:i + chunk], w, use_reentrant=False)
        else:   # the head's soft-capping cap * tanh(z / cap) (spec_train.chunk_ce_capped)
            from spec_train import chunk_ce_capped
            loss = loss + checkpoint(chunk_ce_capped, h[i:i + chunk], t[i:i + chunk], w, LOGIT_CAP, use_reentrant=False)
    return loss, int(m.sum())


@torch.no_grad()
def evaluate(model, enc: Encoder, rows: list[dict], device, limit: int | None = None, prefix: str = "val") -> dict:
    model.eval()
    tot, n, per = 0.0, 0, {}
    for row in rows[:limit] if limit else rows:
        loss, k = step_loss(model, enc(row), device)
        tot += float(loss)
        n += k
        t = per.setdefault(row["task"], [0.0, 0])
        t[0] += float(loss)
        t[1] += k
    model.train()
    return {f"{prefix}_loss": tot / max(1, n), f"{prefix}_tokens": n,
            **{f"{prefix}_loss_{t}": v[0] / max(1, v[1]) for t, v in per.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="model folder (default: the --spec model's folder)")
    ap.add_argument("--spec", default=model_specs.REFERENCE, choices=sorted(model_specs.SPECS),
                    help="model specification (model_specs.py); the default is the stored Qwen run's")
    ap.add_argument("--ce-chunk", type=int, default=1024,
                    help="memory fallback, recorded as a deviation: target positions per chunk of the loss (the same "
                         "sum, a smaller peak of the output head's logits; kept out of config.json at 1024)")
    ap.add_argument("--base-4bit", action="store_true",
                    help="memory fallback, recorded as a deviation: the full run on a 4-bit NF4 base (kept out of "
                         "config.json when not set)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--tokens-per-step", type=int, default=32768)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=16384,
                    help="conversations longer than this (tokens) are skipped; 0 keeps all")
    ap.add_argument("--val-every", type=int, default=50, help="steps between validations (0: per epoch only)")
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--gdn-in-proj", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="4-bit base, two steps on the longest conversations")
    ap.add_argument("--dry-steps", type=int, default=2)
    ap.add_argument("--dry-max-len", type=int, default=8192, help="dry run: longest conversation used (tokens)")
    ap.add_argument("--gpu-cap-gb", type=float, default=18.0, help="dry run: per-process GPU memory cap (GiB)")
    ap.add_argument("--dry-bf16", action="store_true",
                    help="dry run with the bf16 base of the full run (a memory probe) in place of the 4-bit base")
    ap.add_argument("--lengths-only", action="store_true")
    ap.add_argument("--config-only", default=None, metavar="PATH",
                    help="write the config.json this run would write to PATH and stop (no GPU, --out not created)")
    ap.add_argument("--expect-params", type=int, default=None,
                    help="stop with exit code 4 before the first step when the trainable parameter count differs")
    ap.add_argument("--val-extra", default=None,
                    help="second validation file, evaluated for monitoring only (no effect on the optimisation)")
    ap.add_argument("--val-extra-every", type=int, default=0,
                    help="steps between evaluations of --val-extra (0: at the epoch ends only)")
    a = ap.parse_args()
    spec = model_specs.get(a.spec)
    ref = a.spec == model_specs.REFERENCE
    a.model = a.model or spec.path
    if ref:
        assert spec.target_regex == TARGET_BASE, "model_specs.QWEN_TARGET differs from TARGET_BASE"
    elif a.gdn_in_proj:
        raise SystemExit("--gdn-in-proj applies to the Qwen3.5 linear-attention layers only")
    global LOGIT_CAP, CE_CHUNK
    LOGIT_CAP = None if ref else spec.logit_softcap
    CE_CHUNK = a.ce_chunk
    target = None if ref else spec.target_regex
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    if not a.config_only:
        out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoProcessor
    import transformers
    proc = AutoProcessor.from_pretrained(a.model)
    if ref:
        enc = Encoder(proc)
    else:
        from spec_train import SpecEncoder, image_tokens as spec_image_tokens
        enc = SpecEncoder(proc, spec)
    train, val = read_rows(a.train), read_rows(a.val)
    pads = {r["image"].get("pad") for r in train + val}      # the square canvas of every sent image (1,000 stored)
    assert len(pads) == 1, f"conversations with different canvas sizes: {sorted(pads, key=str)}"
    side = int(pads.pop() or 1000)
    n_img = image_tokens(proc, side) if ref else spec_image_tokens(proc, spec, side)
    t0 = time.time()
    lens = [enc.lengths(r, n_img) for r in train]
    vlens = [enc.lengths(r, n_img) for r in val]
    longest = max(l for l, _ in lens + vlens)
    max_len = a.max_len or longest
    keep = [i for i, (l, _) in enumerate(lens) if l <= max_len]
    lengths = {"image_tokens": n_img, "train_conversations": len(train), "kept": len(keep),
               "longest": longest, "max_len": max_len, "train_tokens": sum(l for l, _ in lens),
               "train_reply_tokens": sum(r for _, r in lens), "val_tokens": sum(l for l, _ in vlens),
               "seconds": round(time.time() - t0, 1)}
    val_x = []
    if a.val_extra:
        val_x = read_rows(a.val_extra)
        assert {r["image"].get("pad") for r in val_x} <= {r["image"].get("pad") for r in val}, "--val-extra canvas size"
        xl = [enc.lengths(r, n_img)[0] for r in val_x]
        lengths.update(val_extra_conversations=len(val_x), val_extra_tokens=sum(xl), val_extra_longest=max(xl))
        if max(xl) > max_len:
            print(f"--val-extra holds a conversation of {max(xl)} tokens, above max_len {max_len}; stop", flush=True)
            return 5
    if not a.config_only:
        (out / "lengths.json").write_text(json.dumps(lengths, indent=1))
    print(json.dumps(lengths), flush=True)
    if a.lengths_only:
        return 0

    import peft

    def run_config() -> dict:
        cfg = {k: v for k, v in vars(a).items()
               if k not in OUTSIDE_CONFIG and not (k.startswith("val_extra") and not a.val_extra)
               and not (k == "spec" and ref) and not (k == "base_4bit" and not a.base_4bit)
               and not (k == "ce_chunk" and a.ce_chunk == 1024)}
        cfg.update(versions={"torch": torch.__version__, "transformers": transformers.__version__,
                             "peft": peft.__version__, "python": sys.version.split()[0]},
                   target_modules=target or (TARGET_GDN_IN if a.gdn_in_proj else TARGET_BASE), lengths=lengths)
        return cfg
    if a.config_only:
        Path(a.config_only).parent.mkdir(parents=True, exist_ok=True)
        Path(a.config_only).write_text(json.dumps(run_config(), indent=1))
        return 0
    dev = torch.device("cuda:0")
    if a.dry_run:
        free, total = torch.cuda.mem_get_info(0)
        cap = a.gpu_cap_gb * 2 ** 30
        if free < cap:
            print(f"only {free / 2**30:.1f} GiB free on the GPU, below the {a.gpu_cap_gb} GiB cap; stop", flush=True)
            return 3
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
    (out / "config.json").write_text(json.dumps(run_config(), indent=1))
    t_load = time.time()
    model = load_model(a.model, (a.dry_run and not a.dry_bf16) or a.base_4bit, a.gdn_in_proj, a.rank, a.alpha,
                       a.dropout, target=target, skip=("visual", "lm_head") if ref else spec.quant_skip)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model loaded in {time.time() - t_load:.0f} s; trainable parameters {n_tr:,}", flush=True)
    if a.expect_params is not None and n_tr != a.expect_params:
        print(f"trainable parameters {n_tr:,} != expected {a.expect_params:,}; stop", flush=True)
        return 4
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    model.train()
    log = open(out / "log.jsonl", "a")

    if a.dry_run:
        order = sorted((i for i in keep if lens[i][0] <= a.dry_max_len), key=lambda i: -lens[i][0])[:a.dry_steps]
        steps = [[i] for i in order]
        total_steps, epochs = len(steps), 1
    else:
        tl = [lens[i][0] for i in keep]
        n_epochs = math.ceil(a.epochs)
        plan = []
        for e in range(n_epochs):
            st = [[keep[j] for j in s] for s in make_steps(tl, a.tokens_per_step, a.seed + e)]
            if e + 1 > a.epochs:   # fractional last epoch
                st = st[:int(len(st) * (a.epochs - e))]
            plan.append(st)
        total_steps, epochs = sum(len(s) for s in plan), n_epochs
    warm = max(1, int(a.warmup_frac * total_steps))
    gstep, t_start = 0, time.time()
    for ep in range(epochs):
        ep_steps = steps if a.dry_run else plan[ep]
        for s in ep_steps:
            ts = time.time()
            lr = lr_at(gstep, total_steps, warm, a.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            n_tgt = sum(lens[i][1] for i in s)
            tot_loss, tok = 0.0, 0
            for i in s:
                loss, k = step_loss(model, enc(train[i]), dev)
                (loss / n_tgt).backward()
                tot_loss += float(loss.detach())
                tok += lens[i][0]
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1
            rec = {"step": gstep, "epoch": ep + 1, "lr": lr, "loss": tot_loss / max(1, n_tgt), "grad_norm": gn,
                   "conversations": len(s), "tokens": tok, "seconds": round(time.time() - ts, 2),
                   "max_mem_gib": round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if not a.dry_run and a.val_every and gstep % a.val_every == 0:
                v = {"step": gstep, **evaluate(model, enc, val, dev)}
                log.write(json.dumps(v) + "\n")
                log.flush()
                print(json.dumps(v), flush=True)
            if not a.dry_run and val_x and a.val_extra_every and gstep % a.val_extra_every == 0:
                v = {"step": gstep, **evaluate(model, enc, val_x, dev, prefix="val_extra")}
                log.write(json.dumps(v) + "\n")
                log.flush()
                print(json.dumps(v), flush=True)
        if not a.dry_run:
            v = {"step": gstep, "epoch_end": ep + 1, **evaluate(model, enc, val, dev)}
            log.write(json.dumps(v) + "\n")
            print(json.dumps(v), flush=True)
            if val_x:
                v = {"step": gstep, "epoch_end": ep + 1, **evaluate(model, enc, val_x, dev, prefix="val_extra")}
                log.write(json.dumps(v) + "\n")
                print(json.dumps(v), flush=True)
            model.save_pretrained(out / f"epoch{ep + 1}")
    summary = {"steps": gstep, "seconds": round(time.time() - t_start, 1), "trainable_parameters": n_tr,
               **({"expected_parameters": a.expect_params} if a.expect_params is not None else {}),
               "max_mem_gib": round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 2),
               "tokens_per_second": None}
    if a.dry_run:
        tok = sum(lens[i][0] for s in steps for i in s)
        summary["tokens_per_second"] = round(tok / max(1e-9, summary["seconds"]), 1)
        summary["dry_val"] = evaluate(model, enc, val, dev, limit=1)
        if val_x:
            summary["dry_val_extra"] = evaluate(model, enc, val_x, dev, limit=1, prefix="val_extra")
        model.save_pretrained(out / "dryrun_adapter")
    else:   # final = the last epoch's adapter (a link, so the 0.26 GB adapter is stored once)
        fin = out / "final"
        if fin.is_symlink() or fin.exists():
            fin.unlink()
        fin.symlink_to(f"epoch{epochs}", target_is_directory=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
