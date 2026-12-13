"""Per-prompt limits, worst-case call costs and the running account of one prompt.

The switch. LOW_BUDGET below is the one branch between the two plans, on the per-prompt credit limit read from
pricing.json (credits_per_prompt); pipeline.py follows it.

* At the full limit of 5,000,000 credits (or above), LOW_BUDGET is False. The miner runs its standard planner and
  reserve accounting unchanged, and sends the same requests as before the switch existed.
* Below the full limit, LOW_BUDGET is True and the reduced-budget rules run (pipeline.py):
  - every call is sent only if its worst case at its full output cap, with those of the calls before it in its batch,
    fits under the limit itself (less HARD_ROOM, kept for input tokens above the chars / 3 estimate);
  - the tail rounds after the last step run only when every round of the plan went out at its planned model and
    effort, so they are the first to go;
  - the planner then cuts in this order: rounds 17-9 move from xhigh to high (latest first), as the standard planner
    lowers them; the gpt-6-astra rounds 7, 5 and 2 move to xhigh (latest first), as the standard planner moves them;
    rounds 17-9 are dropped (latest first); only then do rounds 8-5 move from max to xhigh, then to high, and then are
    dropped (latest first); last, rounds 4-2 move to high. The first round is never lowered by the planner;
  - a gate ask is capped at 4,096 output tokens, and a gate runs only when all its asks fit;
  - the final select's reserve is never held (one survivor);
  - each module-writing call is held at its parent module's size plus an allowance;
  - the rewrite that removes a whole-object stretch from the chosen module is held at its full output cap and sent
    only when that fits under the limit itself; otherwise the shipped-module check falls back to the newest module
    without the stretch;
  - SAFETY is 6% of the limit, and never less than 150,000 credits;
  - from round 12 (step index LATE_FROM) to the end of the chain each pipeline budgets on its LateRules: SAFETY 3% of
    the limit (never less than 90,000 credits), 1,500 input tokens per image, a 30,000-token held reserve for a Sol
    rewrite at the 44,000 cap, and the held output caps of pipeline.py (each request carries the cap held for it).

pricing.json must carry the round's limit: the replay rejects any prompt that goes over it.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path

PRICING = json.loads(Path(__file__).with_name("pricing.json").read_text())
CREDIT_LIMIT = PRICING["credits_per_prompt"]
CALL_LIMIT = PRICING["calls_per_prompt"]
LONG_CONTEXT = PRICING["long_context_above_input_tokens"]
FULL_LIMIT = 5_000_000  # the per-prompt credit limit the standard plan is made for
LOW_BUDGET = CREDIT_LIMIT < FULL_LIMIT  # the switch (see the module docstring)
SAFETY = max(0.06, 150_000 / max(CREDIT_LIMIT, 150_000)) if LOW_BUDGET else 0.06  # all of it at a limit of 150,000 or less
HARD_ROOM = 0.01  # below the full limit: share of the limit the full-cap check keeps back
TOKENS_PER_IMAGE = 3000
CHARS_PER_TOKEN = 3.0


def call_credits(model: str, input_tokens: int, output_tokens: int) -> float:
    weights = PRICING["models"][model]
    long = input_tokens > LONG_CONTEXT
    return (input_tokens * weights["long_input_credits_per_token" if long else "input_credits_per_token"]
            + output_tokens * weights["long_output_credits_per_token" if long else "output_credits_per_token"])


RESERVE_OUTPUT = {("gpt-6-astra", 22000): 18500, ("gpt-6.2-sol", 44000): 36000, ("gpt-6.2-sol", 32768): 24000,
                  ("gpt-6.2-sol", 8192): 2048}

# Late rounds: from step index LATE_FROM (11 = round 12) on, each Pipeline budgets on its own LateRules (pipeline.py); its
# Budget reads that SAFETY, and worst_case / exact_case / sized_output / estimate take the rules as a required keyword, so
# several pipelines in one process never share this state. Off = the standard values exactly.
LATE_FROM = 11  # step index (round 12)
LATE_SAFETY = max(0.03, 90_000 / max(CREDIT_LIMIT, 90_000)) if LOW_BUDGET else SAFETY  # 3% (90k floor) below the full limit
LATE_TOKENS_PER_IMAGE = 1500  # the budget's input estimate per image only (requests are unchanged)
LATE_RESERVE_SOL44 = 30_000  # the held reserve of a Sol rewrite at the 44,000 cap (standard 36,000)


class LateRules:
    """One pipeline's budget rules. Off: SAFETY, TOKENS_PER_IMAGE and RESERVE_OUTPUT exactly."""

    def __init__(self) -> None:
        self.on = False
        self.safety = SAFETY
        self.tokens_per_image = TOKENS_PER_IMAGE
        self.reserve = dict(RESERVE_OUTPUT)

    def switch(self, on: bool) -> None:
        self.on = bool(on)
        self.safety = LATE_SAFETY if self.on else SAFETY
        self.tokens_per_image = LATE_TOKENS_PER_IMAGE if self.on else TOKENS_PER_IMAGE
        self.reserve = {**RESERVE_OUTPUT, ("gpt-6.2-sol", 44000): LATE_RESERVE_SOL44} if self.on else dict(RESERVE_OUTPUT)

    def reserve_output(self, model: str, cap: int) -> int:
        return self.reserve.get((model, cap), cap)


def worst_case(model: str, text_chars: int, images: int, max_output_tokens: int, *, rules: LateRules) -> float:
    input_tokens = int(text_chars / CHARS_PER_TOKEN) + images * rules.tokens_per_image
    return call_credits(model, input_tokens, rules.reserve_output(model, max_output_tokens))


def exact_case(model: str, text_chars: int, images: int, output_tokens: int, *, rules: LateRules) -> float:
    """worst_case at exactly `output_tokens` output tokens (no RESERVE_OUTPUT lookup): a held reserve or a full cap."""
    return call_credits(model, int(text_chars / CHARS_PER_TOKEN) + images * rules.tokens_per_image, output_tokens)


class Budget:
    def __init__(self, rules: LateRules) -> None:
        self.rules = rules  # this pipeline's rules (SAFETY below)
        self._lock = threading.Lock()
        self.calls = 0
        self.credits = 0.0
        self._reserved_calls = 0
        self._reserved_credits = 0.0

    def allows(self, estimates: list[float], keep_calls: int = 0, keep_credits: float = 0.0) -> bool:
        with self._lock:
            calls = self.calls + self._reserved_calls + len(estimates) + keep_calls
            credits = self.credits + self._reserved_credits + sum(estimates) + keep_credits
            return calls <= CALL_LIMIT and credits <= CREDIT_LIMIT * (1 - self.rules.safety)

    def allows_hard(self, estimates: Sequence[float], keep_calls: int = 0) -> bool:
        """Whether calls costing `estimates` fit the per-prompt limits themselves (less HARD_ROOM), without SAFETY."""
        with self._lock:
            calls = self.calls + self._reserved_calls + len(estimates) + keep_calls
            credits = self.credits + self._reserved_credits + sum(estimates)
            return calls <= CALL_LIMIT and credits <= CREDIT_LIMIT * (1 - HARD_ROOM)

    def reserve(self, estimate: float) -> bool:
        with self._lock:
            if (self.calls + self._reserved_calls + 1 > CALL_LIMIT
                    or self.credits + self._reserved_credits + estimate > CREDIT_LIMIT * (1 - self.rules.safety)):
                return False
            self._reserved_calls += 1
            self._reserved_credits += estimate
            return True

    def reserve_hard(self, estimate: float) -> bool:
        """reserve() against the per-prompt limits themselves (less HARD_ROOM), without SAFETY: only for a call held at
        its full output cap, whose cost can then never pass what is held for it."""
        with self._lock:
            if (self.calls + self._reserved_calls + 1 > CALL_LIMIT
                    or self.credits + self._reserved_credits + estimate > CREDIT_LIMIT * (1 - HARD_ROOM)):
                return False
            self._reserved_calls += 1
            self._reserved_credits += estimate
            return True

    def settle(self, estimate: float, model: str, usage: object | None, unknown: float | None = None) -> None:
        """Releases the call's reservation and charges what it used; without usage, `unknown` (when given) or the estimate."""
        if usage is not None:
            charged = call_credits(model, getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0))
        else:
            charged = estimate if unknown is None else max(estimate, unknown)
        with self._lock:
            self._reserved_calls -= 1
            self._reserved_credits -= estimate
            self.calls += 1
            self.credits += charged
