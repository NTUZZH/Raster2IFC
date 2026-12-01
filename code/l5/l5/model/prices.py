"""Prices per million tokens, USD, and the cost of one call. The only price table in the package."""
from __future__ import annotations

PRICES: dict[str, dict] = {
    # provider price pages read on 2026-10-27; prompts under 272K tokens
    "gpt-6.1-sol": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00,
                    "source": "developers.openai.com/api/docs/pricing, 2026-10-27"},
    "claude-sonnet-5-5": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00,
                          "source": "platform.claude.com/docs/en/about-claude/pricing, 2026-10-27"},
    # Gemini 4 Argon, Standard paid tier: image input billed as input; output includes thinking tokens; implicit
    # caching only (no cache-write charge). The page lists USD 4.00 / 0.20 / 20.00 from 2026-12-01.
    "gemini-4-argon": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.00, "output": 10.00,
                       "source": "ai.google.dev/gemini-api/docs/pricing, 2026-10-27"},
    "gemini-3.8-flash": {"input": 0.75, "cached_input": 0.075, "cache_write": 0.75, "output": 3.75,
                         "source": "ai.google.dev/gemini-api/docs/pricing, 2026-10-27 (doubles 2027-01-01)"},
    # DeepSeek Flash (DeepSeek-V4.1-Flash-1017), PEAK rates (01:00-04:00 and 06:00-10:00 UTC on weekdays); off-peak
    # rates are half. The ledger charges the peak rate at all hours, an upper bound for the spending cap.
    "deepseek-flash": {"input": 0.30, "cached_input": 0.006, "cache_write": 0.30, "output": 1.20,
                       "source": "api-docs.deepseek.com/quick_start/pricing, 2026-10-27, peak rates"},
    # a locally served model costs no API money; GPU hours are recorded elsewhere
    "local": {"input": 0.0, "cached_input": 0.0, "cache_write": 0.0, "output": 0.0, "source": "local server"},
}


def cost_usd(price_key: str, usage: dict) -> float:
    """Cost of one call in USD from a normalised usage dict.

    usage: input_tokens (all input tokens, cached and cache writes included), cached_tokens (input read from
    the cache), cache_write_tokens (input written to the cache), output_tokens (reasoning included).
    """
    p = PRICES[price_key]
    inp = int(usage.get("input_tokens") or 0)
    cached = int(usage.get("cached_tokens") or 0)
    write = int(usage.get("cache_write_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    return ((inp - cached - write) * p["input"] + cached * p["cached_input"] + write * p["cache_write"]
            + out * p["output"]) / 1e6
