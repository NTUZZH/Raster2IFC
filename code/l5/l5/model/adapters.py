"""API adapters: one call = one image-plus-text request, with the spending cap, transport retries and a
ledger line. Ported from stage0_src/run_raster.py (`call`).

All adapters send the images first and the prompt text after them, as Stage 0 did. Keys are read from the
environment by the provider SDK when the client is first created, at the first call; nothing here reads,
stores or prints a key.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .ledger import Ledger
from .prices import cost_usd

COMPLETED, INCOMPLETE, FAILED, ERROR = "completed", "incomplete", "failed", "error"


@dataclass
class Reply:
    """One call's outcome. usage: input_tokens, cached_tokens, cache_write_tokens, output_tokens,
    reasoning_tokens (None when the provider does not report it). status: completed | incomplete |
    failed | error. raw: the provider's response object (not serialised)."""
    text: str
    usage: dict
    cost_usd: float
    seconds: float
    status: str
    incomplete_reason: str | None = None
    error: str | None = None
    response_id: str | None = None
    raw: Any = field(default=None, repr=False)
    record: dict = field(default_factory=dict, repr=False)   # the raw-file record of this call


def png_b64(im: Image.Image) -> str:
    """PNG (optimize=True, Stage 0 encoding) as standard base64 text."""
    b = io.BytesIO()
    im.save(b, format="PNG", optimize=True)
    return base64.standard_b64encode(b.getvalue()).decode()


class Adapter:
    """Base class. Subclasses implement `_new_client()`, `_send()` and `_parse()`.

    model: model id as billed. price_key: row of l5.model.prices.PRICES. max_long_side: largest image side
    the API accepts without resampling (None = no limit known); the trace stage caps its crop to it.
    """
    arm = "base"
    max_long_side: int | None = None

    def __init__(self, model: str, ledger: Ledger | None = None, client: Any = None, price_key: str | None = None,
                 transport_attempts: int = 3, retry_sleep_s: float = 10.0):
        self.model = model
        self.ledger = ledger
        self._client = client
        self.price_key = price_key or model
        self.transport_attempts = transport_attempts
        self.retry_sleep_s = retry_sleep_s

    # -- provider hooks
    def _new_client(self) -> Any:
        raise NotImplementedError

    def _send(self, client: Any, prompt: str, images_b64: list[str], reasoning: str, max_output_tokens: int) -> Any:
        raise NotImplementedError

    def _parse(self, resp: Any) -> tuple[str, dict, str, str | None, str | None]:
        """-> (text, usage, status, incomplete_reason, response_id)"""
        raise NotImplementedError

    # -- the call
    def client(self) -> Any:
        if self._client is None:
            self._client = self._new_client()
        return self._client

    def call(self, prompt: str, images: list[Image.Image], reasoning: str, max_output_tokens: int,
             meta: dict | None = None) -> Reply:
        """One request with up to `transport_attempts` tries on an exception (sleep 10, 20 s between them).

        Raises CapReached before sending when the ledger total has reached its cap. Returns the Reply; its
        `record` holds the raw-file record (Stage 0 keys plus image_sizes) and the ledger gets one line.
        """
        meta = dict(meta or {})
        if self.ledger is not None:
            self.ledger.check()
        b64 = [png_b64(im) for im in images]
        t0 = time.time()
        resp, err = None, None
        for attempt in range(self.transport_attempts):
            try:
                resp = self._send(self.client(), prompt, b64, reasoning, max_output_tokens)
                err = None
                break
            except Exception as e:  # network or API error: retry, then record
                err = f"{type(e).__name__}: {e}"[:500]
                if attempt + 1 < self.transport_attempts:
                    time.sleep(self.retry_sleep_s * (attempt + 1))
        sec = time.time() - t0
        if resp is None:
            reply = Reply(text="", usage={}, cost_usd=0.0, seconds=sec, status=ERROR, error=err)
        else:
            text, usage, status, inc, rid = self._parse(resp)
            reply = Reply(text=text, usage=usage, cost_usd=cost_usd(self.price_key, usage), seconds=sec,
                          status=status, incomplete_reason=inc, response_id=rid, raw=resp)
        reply.record = self._record(reply, prompt, images, reasoning, max_output_tokens, meta)
        if self.ledger is not None:
            self.ledger.write(reply.record)
        return reply

    def _record(self, r: Reply, prompt: str, images: list[Image.Image], reasoning: str, max_out: int,
                meta: dict) -> dict:
        sizes = [list(im.size) for im in images]
        return dict(meta, model=self.model, arm=self.arm, effort=reasoning, max_output_tokens=max_out,
                    prompt_sha1=hashlib.sha1(prompt.encode()).hexdigest(), prompt_chars=len(prompt),
                    image_size=sizes[0] if sizes else None, image_sizes=sizes, seconds=round(r.seconds, 1),
                    error=r.error, time=time.strftime("%Y-%m-%dT%H:%M:%S"), text=r.text, cost_usd=r.cost_usd,
                    status=r.status, incomplete_reason=r.incomplete_reason, usage=r.usage,
                    response_id=r.response_id)


def _get(obj: Any, *names: str, default=0):
    for n in names:
        obj = getattr(obj, n, None) if obj is not None else None
    return obj if obj is not None else default


class OpenAIResponses(Adapter):
    """OpenAI Responses API, image input at `detail: original`, `reasoning.effort` per stage, no temperature
    (API default). Key: OPENAI_API_KEY, read by the SDK when the client is created."""
    arm = "openai"
    max_long_side = None

    def __init__(self, model: str = "gpt-6.1-sol", **kw):
        super().__init__(model, **kw)

    def _new_client(self):
        import openai
        return openai.OpenAI(max_retries=2, timeout=900)

    def _send(self, client, prompt, images_b64, reasoning, max_output_tokens):
        content = [{"type": "input_image", "image_url": "data:image/png;base64," + b, "detail": "original"}
                   for b in images_b64]
        content.append({"type": "input_text", "text": prompt})
        return client.responses.create(model=self.model, input=[{"role": "user", "content": content}],
                                       reasoning={"effort": reasoning}, max_output_tokens=max_output_tokens)

    def _parse(self, resp):
        u = resp.usage
        usage = {"input_tokens": _get(u, "input_tokens"),
                 "cached_tokens": _get(u, "input_tokens_details", "cached_tokens"),
                 "cache_write_tokens": 0,
                 "output_tokens": _get(u, "output_tokens"),
                 "reasoning_tokens": _get(u, "output_tokens_details", "reasoning_tokens")}
        inc = getattr(resp, "incomplete_details", None)
        return (resp.output_text or "", usage, resp.status, getattr(inc, "reason", None) if inc else None,
                getattr(resp, "id", None))


# OpenAI-style effort words -> Anthropic output_config.effort levels (low, medium, high, xhigh, max).
# The two APIs calibrate effort differently, so equal words do not mean equal reasoning budgets; the arm
# comparison holds the word fixed and reports the tokens actually spent.
ANTHROPIC_EFFORT = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
                    "xhigh": "xhigh", "max": "max"}


# Thinking per reasoning word for the Anthropic arm (`thinking` argument of AnthropicMessages):
#   'adaptive' (default): thinking={"type": "adaptive"} with output_config.effort = ANTHROPIC_EFFORT[word];
#       the model decides how much to think, the effort level steers the depth; max_tokens = max_output_tokens.
#   'budget': thinking={"type": "enabled", "budget_tokens": ANTHROPIC_THINKING_BUDGET[word]} with the same
#       effort; max_tokens = max_output_tokens + budget, so the reply keeps its full output allowance.
#       claude-sonnet-5-5 rejects it (HTTP 400: '"thinking.type.enabled" is not supported for this model. Use
#       "thinking.type.adaptive" and "output_config.effort" to control thinking behavior.').
#   'omit': no thinking field (the model's default, documented as adaptive for claude-sonnet-5-5). On a
#       trace call at effort medium it spent 0 thinking tokens (usage.output_tokens_details.thinking_tokens).
ANTHROPIC_THINKING_BUDGET = {"none": 2000, "minimal": 2000, "low": 2000, "medium": 8000, "high": 16000,
                             "xhigh": 16000, "max": 16000}
THINKING_MODES = ("adaptive", "budget", "omit")


def anthropic_thinking_spec(mode: str = "adaptive") -> dict:
    """The thinking mapping of the Anthropic arm, for the run config."""
    return {"mode": mode, "effort": dict(ANTHROPIC_EFFORT),
            "budget_tokens": dict(ANTHROPIC_THINKING_BUDGET) if mode == "budget" else None,
            "max_tokens": "max_output_tokens + budget_tokens" if mode == "budget" else "max_output_tokens"}


class AnthropicMessages(Adapter):
    """Anthropic Messages API (streamed, final message collected), base64 PNG image blocks, thinking per the
    `thinking` mode (see ANTHROPIC_THINKING_BUDGET above; default explicit adaptive thinking) with
    `output_config.effort`.

    Differences from the Responses API, recorded here because they touch the contract:
    - the image long side is limited to 2576 px (larger images are resampled by the API, so coordinates
      would no longer be image pixels); `max_long_side` makes the trace stage cap its crop at 2576;
    - `image_limit` (default None, off: the stored runs) = l5.model.image_limit.ANTHROPIC_IMAGE_LIMIT makes the
      trace, refine and detect stages send every image at a scale that fits the interface's whole limit (long side
      and 28 px patch budget; the sent frame states the scale), and call() refuses an image above it;
    - output_tokens includes the thinking tokens; reasoning_tokens = usage.output_tokens_details.thinking_tokens
      when the response reports it, else None;
    - stop_reason 'max_tokens' maps to status 'incomplete' (reason 'max_output_tokens'); 'refusal' maps to
      'failed' with the refusal category; no server-side fallback model is enabled, since a fallback would
      change the arm's model.
    Key: ANTHROPIC_API_KEY (or the SDK's other credential sources), read when the client is created.
    """
    arm = "anthropic"
    max_long_side = 2576

    def __init__(self, model: str = "claude-sonnet-5-5", thinking: str = "adaptive", image_limit: dict | None = None,
                 **kw):
        if thinking not in THINKING_MODES:
            raise ValueError(f"thinking must be one of {THINKING_MODES}")
        super().__init__(model, **kw)
        self.thinking = thinking
        self.image_limit = dict(image_limit) if image_limit else None

    def call(self, prompt, images, reasoning, max_output_tokens, meta=None):
        if self.image_limit:
            from .image_limit import image_fits
            bad = [list(im.size) for im in images if not image_fits(im.size, self.image_limit)]
            if bad:
                raise ValueError(f"image(s) {bad} above the interface's image limit {self.image_limit}")
        return super().call(prompt, images, reasoning, max_output_tokens, meta)

    def _new_client(self):
        import anthropic
        return anthropic.Anthropic(max_retries=2, timeout=900)

    def request_args(self, reasoning: str, max_output_tokens: int) -> dict:
        """max_tokens, output_config and thinking of one request (mapping in ANTHROPIC_THINKING_BUDGET)."""
        kw = {"max_tokens": int(max_output_tokens),
              "output_config": {"effort": ANTHROPIC_EFFORT.get(reasoning, reasoning)}}
        if self.thinking == "adaptive":
            kw["thinking"] = {"type": "adaptive"}
        elif self.thinking == "budget":
            b = ANTHROPIC_THINKING_BUDGET.get(reasoning, ANTHROPIC_THINKING_BUDGET["medium"])
            kw["thinking"] = {"type": "enabled", "budget_tokens": b}
            kw["max_tokens"] = int(max_output_tokens) + b
        return kw

    def _send(self, client, prompt, images_b64, reasoning, max_output_tokens):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}}
                   for b in images_b64]
        content.append({"type": "text", "text": prompt})
        with client.messages.stream(model=self.model, messages=[{"role": "user", "content": content}],
                                    **self.request_args(reasoning, max_output_tokens)) as stream:
            return stream.get_final_message()

    def _parse(self, msg):
        text = "".join(getattr(b, "text", "") for b in (msg.content or []) if getattr(b, "type", "") == "text")
        u = msg.usage
        uncached = _get(u, "input_tokens")
        read = _get(u, "cache_read_input_tokens")
        write = _get(u, "cache_creation_input_tokens")
        usage = {"input_tokens": uncached + read + write, "cached_tokens": read, "cache_write_tokens": write,
                 "output_tokens": _get(u, "output_tokens"),
                 "reasoning_tokens": _get(u, "output_tokens_details", "thinking_tokens", default=None)}
        sr = getattr(msg, "stop_reason", None)
        if sr in ("end_turn", "stop_sequence"):
            status, inc = COMPLETED, None
        elif sr == "max_tokens":
            status, inc = INCOMPLETE, "max_output_tokens"
        elif sr == "refusal":
            cat = _get(msg, "stop_details", "category", default=None)
            status, inc = FAILED, f"refusal:{cat}"
        else:
            status, inc = FAILED, f"stop_reason:{sr}"
        return text, usage, status, inc, getattr(msg, "id", None)


class OpenAICompatible(Adapter):
    """An OpenAI-compatible Chat Completions server (a local vLLM server), image as a data URL.

    The reasoning word is sent as `reasoning_effort` only when `send_reasoning` is true (vLLM ignores or
    rejects it depending on the served model). The key, if the server needs one, is read from the
    environment variable named by `key_env` at client creation; otherwise the placeholder 'EMPTY' is sent.
    finish_reason 'length' maps to status 'incomplete'. Cost is zero (price row 'local').

    Thinking models (Qwen3.x): `enable_thinking` True/False is sent as chat_template_kwargs.enable_thinking
    (None sends nothing, the chat template's default). When the server runs without a reasoning parser, the
    thinking text arrives inside `content` and ends at '</think>'; the reply text is then the part after the
    last '</think>' (a reply cut off inside its thinking ends as 'incomplete' anyway), and the thinking length is
    recorded in usage['thinking_chars']. A server-side reasoning parser returns it in reasoning_content instead.

    Context limit: vLLM rejects (HTTP 400) a request whose prompt plus max_tokens exceeds the served context.
    With `context_len` set, max_tokens is lowered to context_len minus an upper estimate of the prompt tokens
    (ceil(w/32) * ceil(h/32) per image, the Qwen-VL patch-16 merge-2 grid, plus len(prompt)/3 + 256), so the
    doubled retry of call_json after an incomplete reply gets the room that is left in place of an error. The
    requested and the sent budget are both recorded (`max_output_tokens`, usage['max_tokens_sent']).

    Square canvas (`pad_square`, needs max_long_side = S): every image (whose long side the pipeline already
    capped at S) is pasted at the top-left corner of a white S x S canvas before it is sent. Qwen-VL models answer
    in a 0-1000 frame normalised to the image as often as in pixels, whatever the prompt says; on a 1000 x 1000
    canvas both readings give the same number, and the origin and the stated W x H of the image are unchanged, so
    the reply is in the sent-image pixel frame either way. The record keeps the canvas size and `padded_from`.

    Decoding (`temperature`): None (default, the stored runs) sends no sampling field, so the server samples with its
    defaults (vLLM 0.27.1 without a generation config: temperature 1.0, top_p 1.0, top_k off, no seed). A number is
    sent as `temperature` with every request; 0 makes the server decode greedily (vLLM: a temperature below 1e-5
    means greedy, and top_p, top_k and min_p are then not used). The value is added to every call record.

    Commercial OpenAI-compatible endpoints (the 'gemini' and 'deepseek' arms of make_adapter, COMPAT_ARMS) use the
    same class with their own `arm` name, base URL, key variable and price row; `extra_body` adds provider fields
    to every request. Usage: a provider that leaves hidden thinking tokens out of completion_tokens but counts
    them in total_tokens gets output_tokens = total_tokens - prompt_tokens (billed as output) and the difference
    as reasoning_tokens; cache hits reported as prompt_cache_hit_tokens count as cached_tokens.
    """
    arm = "local"

    def __init__(self, base_url: str, model: str, key_env: str = "L5_LOCAL_API_KEY", send_reasoning: bool = False,
                 max_long_side: int | None = None, enable_thinking: bool | None = None,
                 context_len: int | None = None, pad_square: bool = False, arm: str = "local",
                 extra_body: dict | None = None, temperature: float | None = None, **kw):
        kw.setdefault("price_key", "local")
        super().__init__(model, **kw)
        self.arm = arm
        self.extra_body = dict(extra_body or {})
        self.base_url = base_url
        self.key_env = key_env
        self.send_reasoning = send_reasoning
        self.max_long_side = max_long_side
        self.enable_thinking = enable_thinking
        self.context_len = context_len
        self.pad_square = pad_square
        self.temperature = None if temperature is None else float(temperature)
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if pad_square and not max_long_side:
            raise ValueError("pad_square needs max_long_side")
        self._tl = threading.local()   # per worker thread: the max_tokens sent by the current call

    def call(self, prompt, images, reasoning, max_output_tokens, meta=None):
        if self.pad_square:
            S, out = int(self.max_long_side), []
            for im in images:
                if max(im.size) <= S and im.size != (S, S):
                    c = Image.new("RGB", (S, S), (255, 255, 255))
                    c.paste(im.convert("RGB"), (0, 0))
                    out.append(c)
                else:
                    out.append(im)
            meta = dict(meta or {}, padded_from=[list(im.size) for im in images])
            images = out
        if self.temperature is not None:
            meta = dict(meta or {}, temperature=self.temperature)
        return super().call(prompt, images, reasoning, max_output_tokens, meta)

    @staticmethod
    def _png_tokens(b64: str) -> int:
        """Visual-token estimate of one base64 PNG from its IHDR width and height (32 px per token side)."""
        head = base64.standard_b64decode(b64[:44])
        w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        return -(-w // 32) * -(-h // 32)

    def sent_max_tokens(self, prompt: str, images_b64: list[str], max_output_tokens: int) -> int:
        if not self.context_len:
            return int(max_output_tokens)
        est = sum(self._png_tokens(b) for b in images_b64) + len(prompt) // 3 + 256
        return int(max(256, min(int(max_output_tokens), self.context_len - est)))

    def _new_client(self):
        import openai
        return openai.OpenAI(base_url=self.base_url, api_key=os.environ.get(self.key_env) or "EMPTY",
                             max_retries=2, timeout=1800)

    def _send(self, client, prompt, images_b64, reasoning, max_output_tokens):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}} for b in images_b64]
        content.append({"type": "text", "text": prompt})
        kw = {"reasoning_effort": reasoning} if self.send_reasoning else {}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        extra = dict(self.extra_body)
        if self.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        if extra:
            kw["extra_body"] = extra
        self._tl.sent = self.sent_max_tokens(prompt, images_b64, max_output_tokens)
        return client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": content}],
                                              max_tokens=self._tl.sent, **kw)

    def _parse(self, resp):
        ch = resp.choices[0] if resp.choices else None
        text = (getattr(getattr(ch, "message", None), "content", None) or "") if ch else ""
        msg = getattr(ch, "message", None) if ch else None
        thinking = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        if "</think>" in text:
            head, text = text.rsplit("</think>", 1)
            thinking, text = thinking + head, text.lstrip()
        u = resp.usage
        pt, ct = _get(u, "prompt_tokens"), _get(u, "completion_tokens")
        hidden = max(0, _get(u, "total_tokens") - pt - ct)
        rt = _get(u, "completion_tokens_details", "reasoning_tokens", default=None)
        usage = {"input_tokens": pt,
                 "cached_tokens": _get(u, "prompt_tokens_details", "cached_tokens") or _get(u, "prompt_cache_hit_tokens"),
                 "cache_write_tokens": 0, "output_tokens": ct + hidden,
                 "reasoning_tokens": max(rt or 0, hidden) if (rt is not None or hidden) else None,
                 "thinking_chars": len(thinking), "max_tokens_sent": getattr(self._tl, "sent", None)}
        fr = getattr(ch, "finish_reason", None) if ch else None
        if fr == "stop":
            status, inc = COMPLETED, None
        elif fr == "length":
            status, inc = INCOMPLETE, "max_output_tokens"
        else:
            status, inc = FAILED, f"finish_reason:{fr}"
        return text, usage, status, inc, getattr(resp, "id", None)


# Commercial arms served through OpenAICompatible (provider documentation read on 2026-10-27): default model, endpoint and the environment variable of the key.
COMPAT_ARMS = {
    "gemini": {"model": "gemini-4-argon", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY"},
    "deepseek": {"model": "deepseek-flash", "base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY"},
}


def make_adapter(arm: str, ledger: Ledger | None = None, model: str | None = None, base_url: str | None = None,
                 **kw) -> Adapter:
    """Adapter for an arm name: 'openai' (gpt-6.1-sol), 'anthropic' (claude-sonnet-5-5), 'local'
    (OpenAI-compatible server at `base_url`, `model` required), or a commercial OpenAI-compatible arm of
    COMPAT_ARMS ('gemini', 'deepseek'; the price row is the model id)."""
    if arm in COMPAT_ARMS:
        d = COMPAT_ARMS[arm]
        m = model or d["model"]
        kw.setdefault("price_key", m)
        kw.setdefault("key_env", d["key_env"])
        return OpenAICompatible(base_url or d["base_url"], m, ledger=ledger, arm=arm, **kw)
    if arm == "openai":
        return OpenAIResponses(model or "gpt-6.1-sol", ledger=ledger, **kw)
    if arm == "anthropic":
        return AnthropicMessages(model or "claude-sonnet-5-5", ledger=ledger, **kw)
    if arm == "local":
        if not (base_url and model):
            raise ValueError("the local arm needs base_url and model")
        return OpenAICompatible(base_url, model, ledger=ledger, **kw)
    raise ValueError(f"unknown arm {arm!r}")
