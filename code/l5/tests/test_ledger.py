"""The cost ledger and its hard cap."""
import json

import pytest

from l5.model import CapReached, Ledger, cost_usd


def test_cap_stops_before_the_call(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", cap_usd=0.05)
    led.check()
    led.write({"run": "r", "plan": "a", "stage": "detect", "cost_usd": 0.03})
    led.check()
    led.write({"run": "r", "plan": "a", "stage": "trace", "cost_usd": 0.03})
    with pytest.raises(CapReached):
        led.check()


def test_total_is_read_back_on_resume(tmp_path):
    p = tmp_path / "l.jsonl"
    Ledger(p).write({"cost_usd": 0.5, "usage": {"input_tokens": 1}})
    p.open("a").write("not json\n")
    led = Ledger(p, cap_usd=0.5)
    assert led.total == pytest.approx(0.5)
    with pytest.raises(CapReached):
        led.check()
    line = json.loads(p.read_text().splitlines()[0])
    assert set(line) >= {"run", "plan", "stage", "attempt", "model", "effort", "prompt_sha1", "image_sizes",
                         "seconds", "usage", "cost_usd"}


def test_prices():
    u = {"input_tokens": 1_000_000, "cached_tokens": 200_000, "output_tokens": 100_000}
    assert cost_usd("gpt-6.1-sol", u) == pytest.approx(0.8 * 2.0 + 0.2 * 0.1 + 0.1 * 10.0)
    assert cost_usd("local", u) == 0.0
