"""Training helpers for the models of model_specs.py other than the stored Qwen arm: the conversation encoder, the
image-token count, the soft-capped chunked cross-entropy and the adapter parameter count from the configuration.

The training sequence is the one of train_lora.py for Qwen, written for any chat template: the user turn rendered by
the model's own chat template with add_generation_prompt=True and enable_thinking=False (the prompt the vLLM server
builds for the local arm's request), then the reply and the token that closes the assistant turn (spec.end_text:
'<turn|>' for Gemma 4, '<|endoftext|>' for GLM-4.6V, '<|im_end|>' for Qwen). Labels: -100 on every prompt token
(the image tokens included), the reply tokens and the end token as targets. The image is the 1,000 px square the
local arm sends (images.sent_image), processed by the model's own processor with spec.processor_kwargs (Gemma 4:
max_soft_tokens 1120, the same value the server gets through --mm-processor-kwargs). Text is tokenized without
added special tokens, as vLLM does for a chat request (the templates write their own <bos> or [gMASK]<sop>).
Every per-token tensor the processor returns (mm_token_type_ids) is extended with zeros over the reply; the others
(pixel_values, image_grid_thw, image_position_ids) pass through.

Lengths without the image: the processor's expansion of the image placeholder adds a fixed number of tokens for a
1,000 x 1,000 image (every sent image is that square), measured once with a white square: total = tokens of the
rendered prompt text + that number + reply tokens.

Attention over the image (spec.image_attention, align_image_attention; Gemma 4 12B only). Building a SpecEncoder
for a spec with image_attention "sliding_only" makes the model's forward use the image mask the server computes:
the image tokens attend to each other in both directions on the sliding-window layers, within the window, and
causally on the full-attention layers. Without it, transformers' Gemma 4 forward, called with a 2-D attention mask
(the training step, evaluate() and generate() with the default cache), makes the image block bidirectional on all
48 layers and ignores the window, a mask that neither the server nor the model's own generate-time mask uses.

  python -I spec_train.py params <key>     trainable parameters and targeted modules, from config.json on the meta
                                           device (no weights read)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_specs  # noqa: E402
from images import sent_image  # noqa: E402

CANVAS = 1000


def load_processor(spec):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(spec.path)


IMAGE_ATTENTION = ("", "sliding_only")


def align_image_attention(spec) -> bool:
    """Give the training stack the attention over the image that the server computes (spec.image_attention).

    "sliding_only" (Gemma 4 12B, transformers 5.14.1 and 5.15.1): the forward of Gemma4UnifiedModel builds its masks
    with masking_utils.create_masks_for_generate and the image's block_sequence_ids, i.e. the image block attends in
    both directions on all 48 layers, past the sliding window (the Gemma 3 rule). The model's generate-time mask
    (Gemma4UnifiedForConditionalGeneration.create_masks_for_generate -> create_masks_for_vision_model: "Gemma 4
    explicitly disables bidirectional attention on global attention layers") and vLLM 0.27.1 (gemma4_mm: the image
    range is cleared on full-attention layers and clamped to the window on sliding layers) use causal attention on
    the 8 full-attention layers and AND(window, OR(causal, image block)) on the 40 sliding layers. The module's mask
    function is replaced by one that sends every call carrying an image block (some block id >= 0) to
    create_masks_for_vision_model and every other call (text-only rows, decoding steps after the prompt) to the
    original. Idempotent; returns whether the replacement is active. Any other spec ("" : Qwen, GLM) is left alone."""
    mode = getattr(spec, "image_attention", "")
    if mode not in IMAGE_ATTENTION:
        raise ValueError(f"unknown image_attention {mode!r}")
    if mode != "sliding_only":
        return False
    from transformers.models.gemma4_unified import modeling_gemma4_unified as mg
    cur = mg.create_masks_for_generate
    if getattr(cur, "l5_image_attention", None) == mode:
        return True
    vision = mg.create_masks_for_vision_model

    def create_masks_for_generate(config, inputs_embeds, attention_mask, past_key_values, position_ids=None,
                                  block_sequence_ids=None, **kwargs):
        if block_sequence_ids is not None and not kwargs and bool((block_sequence_ids >= 0).any()):
            return vision(config=config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                          past_key_values=past_key_values, position_ids=position_ids,
                          block_sequence_ids=block_sequence_ids)
        return cur(config=config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                   past_key_values=past_key_values, position_ids=position_ids,
                   block_sequence_ids=block_sequence_ids, **kwargs)
    create_masks_for_generate.l5_image_attention = mode
    create_masks_for_generate.l5_original = cur
    mg.create_masks_for_generate = create_masks_for_generate
    return True


def image_attention_active(spec) -> bool:
    """Whether the forward of this spec's model currently uses the mask of spec.image_attention."""
    mode = getattr(spec, "image_attention", "")
    if mode != "sliding_only":
        return mode == ""
    from transformers.models.gemma4_unified import modeling_gemma4_unified as mg
    return getattr(mg.create_masks_for_generate, "l5_image_attention", None) == mode


class SpecEncoder:
    """Conversation row -> input_ids, attention_mask, labels and the processor's image tensors, for one spec.
    Creating one aligns the model's attention over the image with the server's (align_image_attention)."""

    def __init__(self, processor, spec):
        self.proc = processor
        self.tok = processor.tokenizer
        self.spec = spec
        self._delta = None
        self.image_attention = align_image_attention(spec)

    def prompt_text(self, row: dict) -> str:
        return self.proc.apply_chat_template([row["messages"][0]], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    def reply_ids(self, row: dict) -> list[int]:
        return self.tok(row["messages"][1]["content"][0]["text"] + self.spec.end_text,
                        add_special_tokens=False)["input_ids"]

    def process(self, text: str, img: Image.Image) -> dict:
        return self.proc(text=[text], images=[img], return_tensors="pt", add_special_tokens=False,
                         **self.spec.processor_kwargs)

    def __call__(self, row: dict, image: Image.Image | None = None) -> dict:
        img = image if image is not None else sent_image(row["image"])
        p = self.process(self.prompt_text(row), img)
        r = torch.tensor([self.reply_ids(row)], dtype=torch.long)
        ids = torch.cat([p["input_ids"], r], 1)
        out = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
               "labels": torch.cat([torch.full_like(p["input_ids"], -100), r], 1)}
        for k, v in p.items():
            if k in ("input_ids", "attention_mask"):
                continue
            if torch.is_tensor(v) and v.dim() == 2 and tuple(v.shape) == tuple(p["input_ids"].shape):
                out[k] = torch.cat([v, torch.zeros((1, r.shape[1]), dtype=v.dtype)], 1)
            else:
                out[k] = v
        return out

    def image_delta(self) -> int:
        """Tokens that the processor adds by expanding the image placeholder of a 1,000 px square."""
        if self._delta is None:
            row = {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "x"}]}]}
            t = self.prompt_text(row)
            white = Image.new("RGB", (CANVAS, CANVAS), (255, 255, 255))
            n_full = int(self.process(t, white)["input_ids"].shape[1])
            self._delta = n_full - len(self.tok(t, add_special_tokens=False)["input_ids"])
        return self._delta

    def lengths(self, row: dict, n_img: int | None = None) -> tuple[int, int]:
        """(total tokens, reply tokens); n_img is unused (train_lora.py's signature)."""
        n_prompt = len(self.tok(self.prompt_text(row), add_special_tokens=False)["input_ids"]) + self.image_delta()
        n_reply = len(self.reply_ids(row))
        return n_prompt + n_reply, n_reply


def image_tokens(processor, spec, side: int = CANVAS) -> int:
    """Image tokens of one side x side image (the soft tokens that carry the picture, without begin/end marks)."""
    img = Image.new("RGB", (side, side), (255, 255, 255))
    ip = processor.image_processor(images=[img], return_tensors="pt", **spec.processor_kwargs)
    if "image_grid_thw" in ip:
        g = ip["image_grid_thw"][0]
        return int(g.prod()) // (processor.image_processor.merge_size ** 2)
    if "image_position_ids" in ip:                    # Gemma 4: padded positions are -1
        return int((ip["image_position_ids"][0] != -1).all(-1).sum())
    raise ValueError("unknown image processor output: " + ", ".join(ip))


def chunk_ce_capped(h: torch.Tensor, t: torch.Tensor, w: torch.Tensor, cap: float) -> torch.Tensor:
    """Summed cross-entropy of one chunk with the model head's final logit soft-capping cap * tanh(z / cap)."""
    z = (h @ w.t()).float()
    z = torch.tanh(z / cap) * cap
    return torch.nn.functional.cross_entropy(z, t, reduction="sum")


def _chunk_ce(h: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy((h @ w.t()).float(), t, reduction="sum")


def step_loss(model, batch: dict, device, cap: float | None, chunk: int = 1024) -> tuple[torch.Tensor, int]:
    """train_lora.step_loss with the soft-capping of the patch: summed token cross-entropy of one conversation over
    its target positions, from the last hidden states, in checkpointed chunks of `chunk` positions."""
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
    for i in range(0, h.size(0), chunk):
        if cap is None:
            loss = loss + checkpoint(_chunk_ce, h[i:i + chunk], t[i:i + chunk], w, use_reentrant=False)
        else:
            loss = loss + checkpoint(chunk_ce_capped, h[i:i + chunk], t[i:i + chunk], w, cap, use_reentrant=False)
    return loss, int(m.sum())


adapter_header = model_specs.adapter_header
adapter_problems = model_specs.adapter_problems


def meta_params(spec, rank: int = model_specs.LORA_RANK) -> dict:
    """Trainable parameters (rank x (in + out) per targeted linear module, LoRA without bias, as peft counts them)
    and the module list, from config.json on the meta device."""
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(spec.path)
    with torch.device("meta"):
        m = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    mods = [(n, x.in_features, x.out_features) for n, x in m.named_modules()
            if isinstance(x, torch.nn.Linear) and re.fullmatch(spec.target_regex, n)]
    kinds = {}
    for n, i, o in mods:
        k = re.sub(r"\.\d+\.", ".N.", n)
        kinds[k] = kinds.get(k, 0) + 1
    return {"key": spec.key, "params": sum(rank * (i + o) for _, i, o in mods), "modules": len(mods),
            "outside_language_model": [n for n, _, _ in mods if not n.startswith("model.language_model.layers.")],
            "kinds": kinds, "total_params": sum(p.numel() for p in m.parameters())}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "params":
        print(json.dumps(meta_params(model_specs.get(sys.argv[2])), indent=1))
    else:
        print(__doc__)
        sys.exit(2)
