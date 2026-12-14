"""Adapters with fake transports (no network, no key): retry rule, budget doubling, resume, status mapping."""
import json
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from l5.model import (RETRY_SUFFIX, AnthropicMessages, Ledger, OpenAICompatible, OpenAIResponses, call_json,
                      make_adapter)
from l5.trace import parse_json

IMG = Image.new("RGB", (64, 48), (255, 255, 255))


def oa_resp(text, status="completed", reason=None, inp=1000, cached=0, out=500):
    return NS(output_text=text, status=status, id="resp_x",
              incomplete_details=NS(reason=reason) if reason else None,
              usage=NS(input_tokens=inp, input_tokens_details=NS(cached_tokens=cached), output_tokens=out,
                       output_tokens_details=NS(reasoning_tokens=100)))


class FakeResponses:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def openai_adapter(replies, tmp_path, cap=10.0):
    fake = FakeResponses(replies)
    ad = OpenAIResponses(ledger=Ledger(tmp_path / "ledger.jsonl", cap), client=NS(responses=fake), retry_sleep_s=0)
    return ad, fake


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_one_retry_on_bad_json(tmp_path):
    ad, fake = openai_adapter([oa_resp("I think the plan is"), oa_resp('{"walls": []}')], tmp_path)
    out = call_json(ad, "PROMPT", [IMG], "medium", 8000, {"run": "r", "plan": "a", "stage": "trace"},
                    tmp_path / "raw" / "trace.json", parse_json)
    assert out["parsed"] == {"walls": []} and out["failure"] is None and len(out["calls"]) == 2
    assert fake.calls[1]["input"][0]["content"][-1]["text"] == "PROMPT" + RETRY_SUFFIX
    assert fake.calls[1]["max_output_tokens"] == 8000
    c0 = fake.calls[0]
    assert c0["model"] == "gpt-6.1-sol" and c0["reasoning"] == {"effort": "medium"}
    assert c0["input"][0]["content"][0]["detail"] == "original" and c0["input"][0]["content"][0]["type"] == "input_image"
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 2
    assert out["cost_usd"] == pytest.approx(2 * (1000 * 2.0 + 500 * 10.0) / 1e6)


def test_incomplete_reply_doubles_the_budget(tmp_path):
    ad, fake = openai_adapter([oa_resp('{"walls": [', "incomplete", "max_output_tokens"), oa_resp('{"walls": []}')],
                              tmp_path)
    out = call_json(ad, "P", [IMG], "medium", 24000, {"run": "r", "plan": "a", "stage": "trace"},
                    tmp_path / "t.json", parse_json)
    assert [c["max_output_tokens"] for c in fake.calls] == [24000, 48000]
    assert out["calls"][0]["status"] == "incomplete" and out["calls"][0]["incomplete_reason"] == "max_output_tokens"
    assert out["parsed"] == {"walls": []}


def test_two_failures_store_the_failure(tmp_path):
    ad, _ = openai_adapter([oa_resp("no"), oa_resp("still no")], tmp_path)
    out = call_json(ad, "P", [IMG], "low", 100, {"run": "r", "plan": "a", "stage": "detect"}, tmp_path / "d.json",
                    parse_json)
    assert out["parsed"] is None and "no JSON object" in out["failure"]


def test_resume_reuses_the_raw_file_and_reparses(tmp_path):
    p = tmp_path / "trace.json"
    p.write_text(json.dumps({"stage": "trace", "plan": "a", "model": "gpt-6.1-sol", "parsed": None, "failure": "x",
                             "calls": [{"status": "completed",
                                        "text": '{"columns":[{"polygon":[1,2],[3,4],[5,6]]}]}', "cost_usd": 0.01,
                                        "seconds": 1.0}], "cost_usd": 0.01, "seconds": 1.0}))
    ad, fake = openai_adapter([], tmp_path)
    out = call_json(ad, "P", [IMG], "medium", 100, {"run": "r", "plan": "a", "stage": "trace"}, p, parse_json)
    assert fake.calls == [] and out["reparsed"] is True
    assert out["parsed"]["columns"][0]["polygon"] == [[1, 2], [3, 4], [5, 6]]


def test_transport_error_is_retried_then_recorded(tmp_path):
    ad, fake = openai_adapter([RuntimeError("net"), oa_resp("{}")], tmp_path)
    reply = ad.call("P", [IMG], "low", 10, {"stage": "s"})
    assert reply.status == "completed" and len(fake.calls) == 2
    ad2, _ = openai_adapter([RuntimeError("a"), RuntimeError("b"), RuntimeError("c")], tmp_path)
    reply2 = ad2.call("P", [IMG], "low", 10, {"stage": "s"})
    assert reply2.status == "error" and reply2.cost_usd == 0.0 and "RuntimeError: c" in reply2.record["error"]


def test_cap_reached_before_any_call(tmp_path):
    from l5.model import CapReached
    led = Ledger(tmp_path / "l.jsonl", 0.0)
    fake = FakeResponses([oa_resp("{}")])
    ad = OpenAIResponses(ledger=led, client=NS(responses=fake))
    with pytest.raises(CapReached):
        ad.call("P", [IMG], "low", 10, {})
    assert fake.calls == []


class FakeStream:
    def __init__(self, msg, sink, kw):
        self.msg, self.sink, self.kw = msg, sink, kw

    def __enter__(self):
        self.sink.append(self.kw)
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


def an_msg(text, stop="end_turn", category=None):
    return NS(id="msg_x", content=[NS(type="thinking", thinking=""), NS(type="text", text=text)], stop_reason=stop,
              stop_details=NS(category=category) if category else None,
              usage=NS(input_tokens=800, cache_read_input_tokens=200, cache_creation_input_tokens=0, output_tokens=300))


def anthropic_adapter(msgs):
    sink = []
    it = iter(msgs)
    client = NS(messages=NS(stream=lambda **kw: FakeStream(next(it), sink, kw)))
    return AnthropicMessages(client=client, retry_sleep_s=0), sink


def test_anthropic_mapping(tmp_path):
    ad, sink = anthropic_adapter([an_msg('{"a": 1', "max_tokens"), an_msg('{"a": 1}')])
    out = call_json(ad, "P", [IMG], "minimal", 1000, {"run": "r", "plan": "a", "stage": "x"}, tmp_path / "x.json",
                    parse_json)
    assert out["parsed"] == {"a": 1}
    assert [k["max_tokens"] for k in sink] == [1000, 2000]
    assert sink[0]["output_config"] == {"effort": "low"} and sink[0]["thinking"] == {"type": "adaptive"}
    blk = sink[0]["messages"][0]["content"][0]
    assert blk["type"] == "image" and blk["source"]["media_type"] == "image/png"
    u = out["calls"][1]["usage"]
    assert u["input_tokens"] == 1000 and u["cached_tokens"] == 200 and u["reasoning_tokens"] is None
    assert out["calls"][1]["cost_usd"] == pytest.approx((800 * 2.0 + 200 * 0.1 + 300 * 10.0) / 1e6)
    assert ad.max_long_side == 2576
    ad2, _ = anthropic_adapter([an_msg("", "refusal", "cyber")])
    r = ad2.call("P", [IMG], "medium", 10, {})
    assert r.status == "failed" and r.incomplete_reason == "refusal:cyber"


def test_anthropic_thinking_modes():
    """budget: the request carries the thinking block and max_tokens = output allowance + budget; the thinking
    token count comes from usage.output_tokens_details; omit sends no thinking field."""
    m = an_msg('{"a": 1}')
    m.usage.output_tokens_details = NS(thinking_tokens=250)
    ad, sink = anthropic_adapter([m, an_msg("{}"), an_msg("{}"), an_msg("{}")])
    ad.thinking = "budget"
    r = ad.call("P", [IMG], "medium", 24000, {})
    assert sink[0]["thinking"] == {"type": "enabled", "budget_tokens": 8000} and sink[0]["max_tokens"] == 32000
    assert sink[0]["output_config"] == {"effort": "medium"} and r.usage["reasoning_tokens"] == 250
    ad.call("P", [IMG], "low", 1000, {})
    ad.call("P", [IMG], "high", 1000, {})
    assert [k["thinking"]["budget_tokens"] for k in sink[1:]] == [2000, 16000]
    assert [k["max_tokens"] for k in sink[1:]] == [3000, 17000]
    ad.thinking = "omit"
    ad.call("P", [IMG], "medium", 1000, {})
    assert "thinking" not in sink[3] and sink[3]["max_tokens"] == 1000
    with pytest.raises(ValueError):
        AnthropicMessages(thinking="enabled")
    from l5.model import anthropic_thinking_spec
    assert anthropic_thinking_spec("budget")["budget_tokens"]["high"] == 16000
    assert anthropic_thinking_spec()["budget_tokens"] is None


def test_openai_compatible_mapping():
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(id="c", choices=[NS(message=NS(content='{"x": 2}'), finish_reason="length")],
                  usage=NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None, completion_tokens_details=None))
    ad = OpenAICompatible("http://127.0.0.1:8000/v1", "qwen-vl", client=NS(chat=NS(completions=NS(create=create))))
    r = ad.call("P", [IMG], "medium", 50, {})
    assert r.status == "incomplete" and r.cost_usd == 0.0 and "reasoning_effort" not in calls[0]
    assert calls[0]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert r.record["image_sizes"] == [[64, 48]]


def test_make_adapter():
    assert make_adapter("openai").model == "gpt-6.1-sol"
    assert make_adapter("anthropic").model == "claude-sonnet-5-5"
    with pytest.raises(ValueError):
        make_adapter("local")


def test_cli_passes_local_options_to_the_adapter_and_the_config(tmp_path):
    """--max-long-side and --send-reasoning reach the local adapter and the run config; other arms ignore them."""
    import cli
    from l5.trace import load_params
    a = cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "local", "--base-url",
                                 "http://127.0.0.1:8000/v1", "--model", "Qwen3.5-9B", "--max-long-side", "1536",
                                 "--send-reasoning", "--local-thinking", "off", "--context-len", "32768",
                                 "--pad-square"])
    kw = cli._adapter_kw(a)
    assert kw == {"max_long_side": 1536, "send_reasoning": True, "enable_thinking": False, "context_len": 32768,
                  "pad_square": True}
    ad = make_adapter("local", model=a.model, base_url=a.base_url, **kw)
    assert ad.max_long_side == 1536 and ad.send_reasoning is True
    cfg = cli._run_config(a, ad, load_params(arm="local"))
    assert cfg["image_sizes"]["api_max_long_side"] == 1536
    assert cfg["local_options"] == {"max_long_side": 1536, "send_reasoning": True, "enable_thinking": False,
                                    "context_len": 32768, "pad_square": True}
    # defaults: no limit, no reasoning word; the Anthropic and OpenAI arms get no local options
    d = cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "local"])
    assert cli._adapter_kw(d) == {"max_long_side": None, "send_reasoning": False, "enable_thinking": None,
                                 "context_len": None, "pad_square": False}
    an = cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "anthropic"])
    assert cli._adapter_kw(an) == {"thinking": "adaptive"}
    oa = cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "openai", "--max-long-side", "999"])
    assert cli._adapter_kw(oa) == {}
    assert cli._run_config(oa, make_adapter("openai"), load_params(arm="openai"))["local_options"] is None


def test_openai_compatible_thinking_text_and_switch():
    """Thinking text inside content is cut at the last '</think>'; enable_thinking goes to chat_template_kwargs."""
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(id="c", choices=[NS(message=NS(content='plan {a} first\n</think>\n\n{"x": 2}'), finish_reason="stop")],
                  usage=NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None, completion_tokens_details=None))
    cl = NS(chat=NS(completions=NS(create=create)))
    r = OpenAICompatible("http://h/v1", "q", client=cl).call("P", [IMG], "medium", 50, {})
    assert r.status == "completed" and r.text == '{"x": 2}' and parse_json(r.text) == {"x": 2}
    assert r.usage["thinking_chars"] == len("plan {a} first\n") and "extra_body" not in calls[0]
    OpenAICompatible("http://h/v1", "q", client=cl, enable_thinking=False).call("P", [IMG], "medium", 50, {})
    assert calls[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_openai_compatible_context_clamp():
    """With context_len, max_tokens is lowered to the room left after the estimated prompt; without it, unchanged."""
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(id="c", choices=[NS(message=NS(content='{"x": 1}'), finish_reason="stop")],
                  usage=NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None, completion_tokens_details=None))
    cl = NS(chat=NS(completions=NS(create=create)))
    big = Image.new("RGB", (3000, 2121), (255, 255, 255))
    r = OpenAICompatible("http://h/v1", "q", client=cl, context_len=32768).call("P" * 3000, [big], "medium", 48000, {})
    est = 94 * 67 + 1000 + 256
    assert calls[0]["max_tokens"] == 32768 - est and r.usage["max_tokens_sent"] == 32768 - est
    OpenAICompatible("http://h/v1", "q", client=cl, context_len=32768).call("P", [IMG], "medium", 8000, {})
    assert calls[1]["max_tokens"] == 8000
    OpenAICompatible("http://h/v1", "q", client=cl).call("P", [big], "medium", 48000, {})
    assert calls[2]["max_tokens"] == 48000


def test_openai_compatible_pad_square_and_detect_limit(tmp_path):
    """pad_square sends S x S canvases with the image at the origin; the detect image respects max_long_side."""
    import base64, io
    from l5.trace.detect import detect_long_side
    sent = []

    def create(**kw):
        sent.append(kw)
        return NS(id="c", choices=[NS(message=NS(content='{"x": 1}'), finish_reason="stop")],
                  usage=NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None, completion_tokens_details=None))
    ad = OpenAICompatible("http://h/v1", "q", client=NS(chat=NS(completions=NS(create=create))), max_long_side=100,
                          pad_square=True)
    im = Image.new("RGB", (60, 40), (0, 0, 0))
    r = ad.call("P", [im], "medium", 50, {})
    url = sent[0]["messages"][0]["content"][0]["image_url"]["url"]
    got = Image.open(io.BytesIO(base64.standard_b64decode(url.split(",", 1)[1]))).convert("RGB")
    assert got.size == (100, 100) and got.getpixel((59, 39)) == (0, 0, 0) and got.getpixel((60, 40)) == (255, 255, 255)
    assert r.record["image_sizes"] == [[100, 100]] and r.record["padded_from"] == [[60, 40]]
    with pytest.raises(ValueError):
        OpenAICompatible("http://h/v1", "q", pad_square=True)
    assert detect_long_side({"long_side": 2048}, None) == 2048
    assert detect_long_side({"long_side": 2048}, 1000) == 1000
    assert detect_long_side({"long_side": 2048}, 2576) == 2048


def test_compat_arms_gemini_and_deepseek(tmp_path):
    """The gemini and deepseek arms use OpenAICompatible with their endpoint, key variable and price row; the
    reasoning word goes out as reasoning_effort; hidden thinking (total_tokens above prompt plus completion) is
    billed as output; prompt_cache_hit_tokens count as cached input; the run config records the options."""
    import cli
    from l5.model import COMPAT_ARMS, cost_usd
    from l5.trace import load_params
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(id="g", choices=[NS(message=NS(content='{"x": 3}'), finish_reason="stop")],
                  usage=NS(prompt_tokens=1000, completion_tokens=200, total_tokens=1500, prompt_tokens_details=None,
                           completion_tokens_details=None))
    cl = NS(chat=NS(completions=NS(create=create)))
    g = make_adapter("gemini", client=cl, send_reasoning=True)
    assert (g.arm, g.model, g.price_key, g.key_env) == ("gemini", "gemini-4-argon", "gemini-4-argon", "GEMINI_API_KEY")
    assert g.base_url == COMPAT_ARMS["gemini"]["base_url"]
    r = g.call("P", [IMG], "medium", 50, {})
    assert calls[0]["reasoning_effort"] == "medium" and "extra_body" not in calls[0]
    assert r.usage["output_tokens"] == 500 and r.usage["reasoning_tokens"] == 300
    assert abs(r.cost_usd - cost_usd("gemini-4-argon", {"input_tokens": 1000, "output_tokens": 500})) < 1e-12
    assert r.record["arm"] == "gemini"

    def create_ds(**kw):
        calls.append(kw)
        return NS(id="d", choices=[NS(message=NS(content='{"x": 4}', reasoning_content="think"), finish_reason="stop")],
                  usage=NS(prompt_tokens=1000, completion_tokens=700, total_tokens=1700, prompt_cache_hit_tokens=600,
                           prompt_tokens_details=None, completion_tokens_details=NS(reasoning_tokens=400)))
    d = make_adapter("deepseek", client=NS(chat=NS(completions=NS(create=create_ds))), extra_body={"thinking": {"type": "enabled"}})
    rd = d.call("P", [IMG], "medium", 50, {})
    assert (d.model, d.key_env, d.base_url) == ("deepseek-flash", "DEEPSEEK_API_KEY", "https://api.deepseek.com")
    assert calls[1]["extra_body"] == {"thinking": {"type": "enabled"}} and "reasoning_effort" not in calls[1]
    assert rd.usage["cached_tokens"] == 600 and rd.usage["output_tokens"] == 700 and rd.usage["reasoning_tokens"] == 400
    assert rd.usage["thinking_chars"] == 5
    # command line and run config
    a = cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "gemini", "--send-reasoning",
                                 "--max-long-side", "1000", "--pad-square"])
    kw = cli._adapter_kw(a)
    assert kw == {"max_long_side": 1000, "send_reasoning": True, "pad_square": True, "extra_body": {}}
    ad = make_adapter("gemini", **kw)
    cfg = cli._run_config(a, ad, load_params(arm="gemini"))
    assert cfg["local_options"] is None and cfg["compat_options"]["key_env"] == "GEMINI_API_KEY"
    assert cfg["compat_options"]["pad_square"] is True and cfg["image_sizes"]["api_max_long_side"] == 1000
    assert cfg["reasoning"] == {"detect": "medium", "trace": "medium", "focus": "medium", "fix": "medium"}
    assert cli._run_config(a, make_adapter("openai"), load_params(arm="openai"))["compat_options"] is None
    ds = make_adapter("deepseek", extra_body={"thinking": {"type": "disabled"}}, max_long_side=1000, pad_square=True)
    co = cli._run_config(a, ds, load_params(arm="deepseek"))["compat_options"]
    assert co["thinking"] == "disabled, no reasoning_effort sent" and co["extra_body"] == {"thinking": {"type": "disabled"}}
    assert cfg["compat_options"]["thinking"] == "provider default, reasoning_effort = the stage's reasoning word"
