"""Specification of the local open-weight reading models: files, serving flags, chat template, the end token of the
assistant turn, the low-rank adapter targets and the trainable parameter count of the rank-32 adapter.

Three models: Qwen3.5-9B (the reference: the local model of the paper's main comparison), and two models from
other developers,
Gemma 4 12B (google/gemma-4-12B-it) and GLM-4.6V-Flash (zai-org/GLM-4.6V-Flash). Pure Python (json, re): importable
from the l5 environment for the serving checks; the training helpers that need torch are in spec_train.py.

Adapter target rule, read off the stored Qwen adapter (adapter_config.json target_modules) and stated for every
model: a LoRA on every linear projection of the attention and of the MLP in every decoder block of the language
model, and on nothing else (vision encoder or patch embedder, multimodal projector, embeddings and output head
frozen); a projection is left out only when vLLM would not apply its LoRA exactly as trained.
  Qwen3.5-9B: 8 full-attention blocks q/k/v/o, 24 linear-attention blocks out_proj (their input projections
    in_proj_qkv/z/a/b are packed by vLLM into one layer of four slices, so they are left out), MLP gate/up/down in
    all 32 blocks: 152 modules, 64,487,424 parameters at rank 32.
  Gemma 4 12B: 40 sliding-window blocks q/k/v/o; 8 full-attention blocks q/o only, because these blocks have no
    v_proj (keys equal values, attention_k_eq_v) and vLLM copies the k_proj weight into the value slot of its fused
    qkv layer, so a k_proj LoRA would change the keys but not the values when served, while in training it changes
    both; MLP gate/up/down in all 48 blocks: 320 modules, 130,023,424 parameters.
  GLM-4.6V-Flash: q/k/v/o and the fused MLP gate_up_proj and down_proj in all 40 blocks (vLLM serves the fused
    gate_up_proj as one slice): 240 modules, 95,191,040 parameters.

Attention over the image (image_attention, serve_env).
Gemma 4 12B has no vision encoder: its decoder reads the 1,089 image tokens of the 1,000 px square, and the model
lets these tokens attend to each other in both directions on its 40 sliding-window layers, within the window of 1,024
positions, and causally on its 8 full-attention layers (image_attention "sliding_only"; spec_train.align_image_attention
gives the training stack this mask). vLLM 0.27.1 applies that mask only in its V1 model runner. Its V2 runner, the
default for this model, drops the bidirectional range of an image longer than the sliding window
(vllm/v1/worker/gpu/attn_utils.compute_mm_prefix_ranges), so the 1,089 image tokens are read causally on every
layer; the server therefore runs with VLLM_USE_V2_MODEL_RUNNER=0 (serve_env), and check_running asserts it.
Qwen3.5-9B and GLM-4.6V-Flash read the image with a vision encoder and attend causally in the decoder on both paths:
no image_attention, no serve_env.

  python -I model_specs.py show <key>                  the specification as JSON
  python -I model_specs.py serve-argv <key> [--adapter DIR]   the `vllm serve` arguments, one per line
  python -I model_specs.py serve-env <key>             NAME=VALUE of the server's environment (spec.serve_env)
  python -I model_specs.py serve-diff <key> [--adapter DIR]   difference from the Qwen server, allow-listed
  python -I model_specs.py check-running <key> [--adapter DIR] the running server's command line against serve-argv
  python -I model_specs.py field <key> <name>          one field (served_base, path, expect_params, ...)
  python -I model_specs.py weights-check <key> [--sha]  the weight files of the pinned revision: sizes (and SHA-256)
  python -I model_specs.py adapter-check <key> <dir>   a saved adapter's tensors, rank and targets against the spec
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Folder of the base-model folders (one per model, named as in SPECS: Qwen3.5-9B, gemma-4-12b-it, GLM-4.6V-Flash,
# each the Hugging Face repository at the pinned revision) and folder of the Python environments that serve them.
MODELS = Path(os.environ.get("RASTER2IFC_MODELS", "models"))
ENVS = Path(os.environ.get("RASTER2IFC_ENVS", "envs"))
# Serving environments: 'vllm' (vLLM 0.27.1, transformers 5.15.1) serves Qwen3.5-9B; 'vllm_gemma' (the same
# vLLM 0.27.1 wheel with transformers 5.14.1) is needed
# for Gemma 4, because vLLM 0.27.1 reads config.head_dim and config.num_key_value_heads of the text config, which
# transformers 5.15.1 refuses for Gemma 4's per-layer head sizes (AmbiguousGlobalPerLayerAttributeError) and 5.14.1
# answers (256 and 8). On 8 stored validation conversations the processor outputs (rendered prompt, token ids, image
# tensors) of both models are byte-identical under the two transformers versions.
PORT = 8000
LORA_RANK = 32
GPU_TOTAL_GIB = 47.26          # "Free memory on device (46.84/47.26 GiB)" in the log of the Qwen server
QWEN_UTIL = 0.60               # the Qwen server's share: 28.36 GiB, of which 18.16 GiB weights and non-torch memory,
QWEN_WEIGHTS_BYTES = 19306310880   # 2.58 GiB activation peak, 0.78 GiB CUDA graphs, 7.62 GiB KV cache (same log)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str                      # model name in the paper
    developer: str
    hf_id: str
    revision: str                  # Hugging Face commit of the files used here
    path: str                      # local folder of the model files (MODELS / <name>)
    served_base: str
    served_ft: str
    end_text: str                  # token that closes the assistant turn; trained after the reply
    gen_prompt: str                # tail of the user turn rendered with add_generation_prompt, enable_thinking=False
    target_regex: str              # peft target_modules (re.fullmatch on module names of the full model)
    expect_params: int             # trainable parameters of the rank-32 adapter
    adapter_modules: int           # targeted linear modules (adapter tensors = 2 x this)
    processor_kwargs: dict = field(default_factory=dict)   # passed to the processor at training and to vLLM
    logit_softcap: float | None = None                     # final logit soft-capping applied by the model's head
    tool_call_parser: str = ""
    gpu_memory_utilization: float = 0.60
    max_model_len: int = 32768
    serve_extra: tuple = ()        # flags that this model needs beyond the Qwen server's (allowed differences)
    quant_skip: tuple = ()         # modules kept in bf16 by the 4-bit dry run (vision part, output head)
    weights_bytes: int = 0         # sum of the safetensors files (download size)
    params_total: int = 0          # parameters of the released weights (safetensors metadata)
    licence: str = ""
    run_tag: str = ""              # evaluation run prefix
    run_suffix: str = ""           # evaluation run suffix
    vllm_env: str = "vllm"         # Python environment that serves the model (ENVS / <name>)
    weight_files: tuple = ()       # (file name, bytes, SHA-256) of the weights at `revision` (Hugging Face API)
    image_attention: str = ""      # "" = the model's own forward; "sliding_only" = Gemma 4's served image mask
    serve_env: tuple = ()          # (NAME, VALUE) pairs set in the server's environment

    @property
    def chat_template(self) -> str:
        return str(Path(self.path) / "chat_template.jinja")

    @property
    def adapter_tensors(self) -> int:
        return 2 * self.adapter_modules

    @property
    def vllm_python(self) -> str:
        return str(ENVS / self.vllm_env / "bin" / "python")

    @property
    def vllm_bin(self) -> str:
        return str(ENVS / self.vllm_env / "bin" / "vllm")


QWEN_TARGET = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.out_proj|"
               r"mlp\.(gate_proj|up_proj|down_proj))")
GEMMA_FULL_LAYERS = (5, 11, 17, 23, 29, 35, 41, 47)   # layer_types == "full_attention" in config.json
GEMMA_TARGET = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
                r"|model\.language_model\.layers\.(?!(?:5|11|17|23|29|35|41|47)\.)\d+\.self_attn\.k_proj")
GLM_TARGET = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_up_proj|down_proj))"


def util_rule(weights_bytes: int) -> float:
    """Server memory share that leaves a model at least the Qwen server's room beyond its weights (KV cache,
    activations, CUDA graphs): 0.60 plus the extra weights as a share of the card, rounded up to 0.05. It sets the
    server's capacity (concurrent sequences), not its outputs."""
    import math
    u = QWEN_UTIL + (weights_bytes - QWEN_WEIGHTS_BYTES) / 2 ** 30 / GPU_TOTAL_GIB
    return math.ceil(round(u * 20, 6)) / 20


SPECS: dict[str, ModelSpec] = {
    "qwen35_9b": ModelSpec(
        key="qwen35_9b", name="Qwen3.5-9B", developer="Alibaba (Qwen team)", hf_id="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        path=str(MODELS / "Qwen3.5-9B"), served_base="Qwen3.5-9B", served_ft="Qwen3.5-9B-ft", end_text="<|im_end|>",
        gen_prompt="<|im_start|>assistant\n<think>\n\n</think>\n\n", target_regex=QWEN_TARGET,
        expect_params=64487424, adapter_modules=152, tool_call_parser="qwen3_xml", gpu_memory_utilization=0.60,
        quant_skip=("visual", "lm_head"), weights_bytes=19306310880, params_total=9409813744,
        licence="Apache 2.0", run_tag="", run_suffix="local"),
    "gemma4_12b": ModelSpec(
        key="gemma4_12b", name="Gemma 4 12B", developer="Google DeepMind", hf_id="google/gemma-4-12B-it",
        revision="43c9d014b231474fa7212dbb48a762566c2b255d", path=str(MODELS / "gemma-4-12b-it"),
        served_base="gemma-4-12b-it", served_ft="gemma-4-12b-it-ft", end_text="<turn|>",
        gen_prompt="<|turn>model\n<|channel>thought\n<channel|>", target_regex=GEMMA_TARGET,
        expect_params=130023424, adapter_modules=320, processor_kwargs={"max_soft_tokens": 1120}, logit_softcap=30.0,
        tool_call_parser="gemma4", gpu_memory_utilization=0.70, max_model_len=33792,
        serve_extra=("--mm-processor-kwargs", '{"max_soft_tokens": 1120}', "--limit-mm-per-prompt", '{"audio": 0}',
                     "--generation-config", "vllm"),
        quant_skip=("embed_vision", "embed_audio", "lm_head"), weights_bytes=23919549408, params_total=11959730224,
        licence="Apache 2.0", run_tag="", run_suffix="gemma", vllm_env="vllm_gemma",
        weight_files=(("model.safetensors", 23919549408,
                       "5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d"),),
        image_attention="sliding_only", serve_env=(("VLLM_USE_V2_MODEL_RUNNER", "0"),)),
    "glm46v_flash": ModelSpec(
        key="glm46v_flash", name="GLM-4.6V-Flash", developer="Zhipu AI (Z.ai)", hf_id="zai-org/GLM-4.6V-Flash",
        revision="411bb4d77144a3f03accbf4b780f5acb8b7cde4e", path=str(MODELS / "GLM-4.6V-Flash"),
        served_base="GLM-4.6V-Flash", served_ft="GLM-4.6V-Flash-ft", end_text="<|endoftext|>",
        gen_prompt="<|assistant|>\n<think></think>\n", target_regex=GLM_TARGET,
        expect_params=95191040, adapter_modules=240, tool_call_parser="glm45", gpu_memory_utilization=0.65,
        max_model_len=33792,
        serve_extra=("--generation-config", "vllm"),
        quant_skip=("visual", "lm_head"), weights_bytes=20585644048, params_total=10292777472,
        licence="MIT", run_tag="", run_suffix="glm", vllm_env="vllm_gemma",
        weight_files=(("model-00001-of-00004.safetensors", 5320911456,
                       "058745e42d1003c9fb6d1707838902478cd5acb0d7cb277a7e074ceaecf06402"),
                      ("model-00002-of-00004.safetensors", 5303216664,
                       "56e35e399921aa4d20ee0e20639bbb7e86e7036b11b74b643487d591206f071c"),
                      ("model-00003-of-00004.safetensors", 5303216664,
                       "7f57230ee36c64f3c5d2986674ddba5db3df26df828db1833f4792d4ef21ce48"),
                      ("model-00004-of-00004.safetensors", 4658299264,
                       "8c12ad6165dc9a2895a46547d611ed24990eae6fb357dddf066e239582fece2e"))),
}
REFERENCE = "qwen35_9b"


def get(key: str) -> ModelSpec:
    if key not in SPECS:
        raise SystemExit(f"unknown model {key!r}; one of {', '.join(SPECS)}")
    return SPECS[key]


# ------------------------------------------------------------------ adapter targets
def derive_target_regex(key: str, config: dict) -> str:
    """The target regex that the rule of the module docstring gives for a model's config.json (used by the tests
    to check the literal regexes above)."""
    if key == "qwen35_9b":
        return QWEN_TARGET
    if key == "glm46v_flash":
        return GLM_TARGET
    if key == "gemma4_12b":
        tc = config["text_config"]
        full = tuple(i for i, t in enumerate(tc["layer_types"]) if t != "sliding_attention")
        if not tc.get("attention_k_eq_v"):
            full = ()
        excl = "|".join(str(i) for i in full)
        return (r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
                + (rf"|model\.language_model\.layers\.(?!(?:{excl})\.)\d+\.self_attn\.k_proj" if excl
                   else r"|model\.language_model\.layers\.\d+\.self_attn\.k_proj"))
    raise KeyError(key)


def matches(spec: ModelSpec, module_name: str) -> bool:
    """peft's rule for a string target_modules: re.fullmatch on the module name."""
    return re.fullmatch(spec.target_regex, module_name) is not None


# ------------------------------------------------------------------ serving
def serve_argv(spec: ModelSpec, adapter: str | None = None) -> list[str]:
    """Arguments after `vllm` of the server: those of the Qwen server of the paper with this model's path, names,
    chat template and tool-call parser, its memory share, its extra flags, and with an adapter --enable-lora,
    rank 32, one adapter, served as spec.served_ft."""
    a = ["serve", spec.path, "--served-model-name", spec.served_base, "--port", str(PORT), "--host", "127.0.0.1",
         "--max-model-len", str(spec.max_model_len), "--gpu-memory-utilization", f"{spec.gpu_memory_utilization:.2f}",
         "--enable-auto-tool-choice", "--tool-call-parser", spec.tool_call_parser, "--chat-template", spec.chat_template,
         *spec.serve_extra]
    if adapter:
        a += ["--enable-lora", "--max-lora-rank", str(LORA_RANK), "--max-loras", "1",
              "--lora-modules", f"{spec.served_ft}={adapter}"]
    return a


def serve_env(spec: ModelSpec) -> list[str]:
    """NAME=VALUE of every environment variable the server of this model needs (empty for Qwen and GLM)."""
    return [f"{k}={v}" for k, v in spec.serve_env]


def process_env(pid: int) -> dict:
    """The environment of a running process (/proc/<pid>/environ)."""
    raw = (Path("/proc") / str(pid) / "environ").read_bytes().decode(errors="replace")
    return dict(x.split("=", 1) for x in raw.split("\0") if "=" in x)


def flags(argv: list[str]) -> dict:
    """{flag: value or True} of a `vllm serve` argument list (positional model path under '<model>')."""
    out, i = {}, 0
    if argv and argv[0] == "serve":
        argv = argv[1:]
    if argv and not argv[0].startswith("--"):
        out["<model>"] = argv[0]
        argv = argv[1:]
    while i < len(argv):
        k = argv[i]
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[k] = argv[i + 1]
            i += 2
        else:
            out[k] = True
            i += 1
    return out


# Differences from the Qwen server that every other model may have: what identifies the model, and the memory share
# (sized by util_rule so that every model keeps the Qwen server's room beyond its weights; it changes capacity, not
# the outputs).
SERVE_ALLOWED = ("<model>", "--served-model-name", "--chat-template", "--tool-call-parser", "--lora-modules",
                 "--gpu-memory-utilization")
# The client clamps a request's output allowance to its own context of 32,768 tokens (run config
# local_options.context_len, the same for every model) minus a prompt estimate calibrated on Qwen's 32 px image grid
# (1,024 tokens per 1,000 px image + chars/3 + 256). GLM-4.6V reads that image as 1,296 tokens and Gemma 4 (1,120 soft
# tokens) as 1,089, Qwen as 961. On the 2,203 stored local-arm calls the estimate falls short of the prompt by up to 432
# tokens for Qwen (a fix prompt dense in coordinates) and, with each model's image tokens and its text-token ratio to
# Qwen, by up to about 590 (Gemma) and 715 (GLM) tokens. A clamped request (9 of the 2,203 Qwen calls, all retries
# with a doubled budget; none exceeded 32,768) then asks for up to that many tokens beyond 32,768, which a 32,768-token
# server rejects (HTTP 400). The new servers accept up to 1,024 tokens more than the client's context, so that no
# request is rejected for this reason; the allowance the client sends is computed exactly as for Qwen.
CLIENT_CONTEXT = 32768
MAX_MODEL_LEN_RANGE = (CLIENT_CONTEXT, CLIENT_CONTEXT + 1024)


def serve_diff(spec: ModelSpec, adapter: str | None = None) -> dict:
    """{"allowed": [...], "extra": [...], "fatal": [...]} of this model's server against the Qwen server with the
    same adapter switch; extra = the flags of spec.serve_extra (documented per model); fatal = anything else."""
    ref = flags(serve_argv(SPECS[REFERENCE], "<adapter>" if adapter else None))
    new = flags(serve_argv(spec, adapter))
    extra_keys = set(flags(["serve", "x", *spec.serve_extra])) - {"<model>"}
    res = {"allowed": [], "extra": [], "fatal": []}
    for k in sorted(set(ref) | set(new)):
        r, n = ref.get(k), new.get(k)
        if r == n:
            continue
        if k == "--max-model-len" and MAX_MODEL_LEN_RANGE[0] <= int(n) <= MAX_MODEL_LEN_RANGE[1]:
            g = "allowed"
        else:
            g = "allowed" if k in SERVE_ALLOWED else "extra" if (k in extra_keys and r is None) else "fatal"
        res[g].append((k, r, n))
    return res


def running_servers() -> list[tuple[int, list[str]]]:
    """(pid, [python, vllm executable, 'serve', ...]) of every running `vllm serve` process (read from /proc)."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        argv = [x for x in argv if x != ""]
        for i, x in enumerate(argv):
            if x.endswith("/vllm") and i + 1 < len(argv) and argv[i + 1] == "serve":
                out.append((int(d.name), argv[max(0, i - 1):]))
                break
    return out


def check_running(spec: ModelSpec, adapter: str | None = None) -> tuple[bool, str]:
    """Whether exactly one vllm server runs and its arguments equal serve_argv(spec, adapter)."""
    want = serve_argv(spec, adapter)
    srv = running_servers()
    if len(srv) != 1:
        return False, f"{len(srv)} vllm servers run: {[p for p, _ in srv]}"
    pid, full = srv[0]
    exe = [x for x in full if x.endswith("/vllm")][0]
    if exe != spec.vllm_bin:
        return False, f"server pid {pid} runs {exe}, expected {spec.vllm_bin}"
    got = full[full.index(exe) + 1:]
    if got != want:
        fg, fw = flags(got), flags(want)
        d = [f"{k}: {fw.get(k)!r} expected, {fg.get(k)!r} running" for k in sorted(set(fg) | set(fw))
             if fg.get(k) != fw.get(k)]
        return False, f"server pid {pid} differs: " + "; ".join(d)
    if spec.serve_env:
        try:
            env = process_env(pid)
        except OSError as e:
            return False, f"server pid {pid}: environment not readable ({e})"
        bad = [f"{k}={v!r} expected, {env.get(k)!r} running" for k, v in spec.serve_env if env.get(k) != v]
        if bad:
            return False, f"server pid {pid} runs the expected arguments but a different environment: " + "; ".join(bad)
        return True, (f"server pid {pid} runs the expected arguments ({len(want)} tokens) and environment "
                      f"({', '.join(serve_env(spec))})")
    return True, f"server pid {pid} runs the expected arguments ({len(want)} tokens)"


def weights_check(spec: ModelSpec, sha: bool = False) -> tuple[bool, list[str]]:
    """Whether every weight file of the pinned revision is present with its size (and SHA-256 when sha=True)."""
    import hashlib
    ok, lines = True, []
    for name, size, digest in spec.weight_files:
        f = Path(spec.path) / name
        if not f.exists():
            ok = False
            lines.append(f"MISSING {f}")
            continue
        if f.stat().st_size != size:
            ok = False
            lines.append(f"SIZE {f}: {f.stat().st_size} != {size}")
            continue
        if sha:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""):
                    h.update(b)
            if h.hexdigest() != digest:
                ok = False
                lines.append(f"SHA256 {f}: {h.hexdigest()} != {digest}")
                continue
        lines.append(f"OK {f} {size}" + (" sha256 ok" if sha else ""))
    return ok, lines


# ------------------------------------------------------------------ saved adapters
def adapter_header(folder: Path) -> list[str]:
    """Tensor names of a saved adapter (safetensors header only)."""
    import struct
    with open(Path(folder) / "adapter_model.safetensors", "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return [k for k in head if k != "__metadata__"]


def adapter_problems(spec: ModelSpec, folder: Path) -> list[str]:
    """What is wrong with a saved adapter for this spec: tensor count, tensors outside the language-model blocks,
    a Gemma 4 k_proj LoRA on a full-attention block, rank, target_modules."""
    names = adapter_header(folder)
    cfg = json.loads((Path(folder) / "adapter_config.json").read_text())
    bad = []
    if len(names) != spec.adapter_tensors:
        bad.append(f"{len(names)} adapter tensors, expected {spec.adapter_tensors}")
    out = [n for n in names if ".language_model.layers." not in n]
    if out:
        bad.append(f"{len(out)} tensors outside the language-model blocks, e.g. {out[0]}")
    if spec.key == "gemma4_12b":
        kf = [n for n in names if any(f".layers.{i}.self_attn.k_proj." in n for i in GEMMA_FULL_LAYERS)]
        if kf:
            bad.append(f"{len(kf)} k_proj tensors on full-attention blocks (vLLM would not serve them as trained)")
    if cfg.get("r") != LORA_RANK:
        bad.append(f"rank {cfg.get('r')}")
    if cfg.get("target_modules") != spec.target_regex:
        bad.append("target_modules differ from the spec")
    return bad


# ------------------------------------------------------------------ command line
def _show(spec: ModelSpec) -> dict:
    d = asdict(spec)
    d.update(chat_template=spec.chat_template, adapter_tensors=spec.adapter_tensors, vllm_python=spec.vllm_python,
             vllm_bin=spec.vllm_bin)
    return d


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd, key = argv[0], argv[1]
    adapter = None
    if "--adapter" in argv:
        adapter = argv[argv.index("--adapter") + 1]
    spec = get(key)
    if cmd == "show":
        print(json.dumps(_show(spec), indent=1))
    elif cmd == "serve-argv":
        print("\n".join(serve_argv(spec, adapter)))
    elif cmd == "serve-env":
        if spec.serve_env:
            print("\n".join(serve_env(spec)))
    elif cmd == "field":
        v = _show(spec)[argv[2]]
        print(json.dumps(v) if isinstance(v, (dict, list, tuple)) else v)
    elif cmd == "serve-diff":
        res = serve_diff(spec, adapter)
        for g in ("allowed", "extra", "fatal"):
            for k, r, n in res[g]:
                print(f"{g.upper()} {k}: {r!r} -> {n!r}")
        print("SERVE_MATCH" if not res["fatal"] else f"SERVE_MISMATCH ({len(res['fatal'])} flags)")
        return 0 if not res["fatal"] else 1
    elif cmd == "weights-check":
        ok, lines = weights_check(spec, "--sha" in argv)
        print("\n".join(lines + ["WEIGHTS_OK" if ok else "WEIGHTS_INCOMPLETE"]))
        return 0 if ok else 1
    elif cmd == "adapter-check":
        bad = adapter_problems(spec, Path(argv[2]))
        print("\n".join(bad + ["ADAPTER_OK" if not bad else "ADAPTER_BAD"]))
        return 0 if not bad else 1
    elif cmd == "check-running":
        ok, msg = check_running(spec, adapter)
        print(("RUNNING_MATCH " if ok else "RUNNING_MISMATCH ") + msg)
        return 0 if ok else 1
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
