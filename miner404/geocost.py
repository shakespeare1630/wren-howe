"""Static estimate of the geometry work a generated module repeats (the module is never executed): open-ended rebuild loops.

The validator gives a module 5 s for module evaluation, generate() and its own pass over the scene. texcost.py estimates the
per-pixel texture loops. This file adds the geometry side, from the module text only. It does not count vertices, draw
calls, geometry-constructor sizes or typed-array sizes: the time of slow geometry goes into JavaScript loops whose trip
counts depend on the data. Geometry gets slow when a module rebuilds it over and over: an OPEN-ENDED REBUILD LOOP,
i.e.
* a loop with no condition and no update (`for (;;)`, `for (init; ;)`) or a constant-true one (`while (true)`,
  `do ... while (true)`, also `1`); a counted loop with an exit test (`for (let row = 0; ; row++)`) is not one,
* whose body, following calls into the module's own functions (CALL_DEPTH deep), runs a loop that pushes into an array
  (`.push(` / `.unshift(`, or a forEach / map / filter / reduce / flatMap callback that pushes): data of a size that is
  only known when it runs, rebuilt on every pass,
as a vertex-budget search that re-triangulates or re-subdivides a surface until it fits (`for (;;) { plan(); if (count <=
budget) break; spacing *= ... }`). Its passes depend on the data, so they cannot be counted from the text: the estimate is
SEARCH_PASSES x SEARCH_PASS_MS, a fixed pass count times a fixed time per pass, set so that a module with such a loop
is over LIMIT_MS. The result is a pure, deterministic function of the text (fixed depth budgets, no clock), so a replay
makes the same decisions."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from . import texcost

LIMIT_MS = texcost.LIMIT_MS  # the same limit as the texture estimate (estimates at or above it are too slow to ship)
SEARCH_PASSES = 10  # passes assumed for an open-ended rebuild loop
SEARCH_PASS_MS = 420.0  # validator ms assumed for one pass
CALL_DEPTH = 12  # nested calls into the module's own functions followed from a loop body
CALLBACKS = ("forEach", "map", "filter", "reduce", "flatMap", "some", "every", "find", "findIndex")
PUSHES = ("push", "unshift")


@dataclass(frozen=True)
class Cost:
    """The estimate (ms) and the open-ended rebuild loops behind it: (function name, 1-based line of the loop)."""
    ms: float
    loops: tuple[tuple[str | None, int], ...]


class _Shape(texcost.Walker):
    """texcost's tokens, bracket pairs and function table (no walk): the loops of the text and what their bodies call."""

    def __init__(self, src: str) -> None:
        super().__init__(src)
        self.src = src
        self.memo: dict[int, bool] = {}

    def loop_stmts(self, a: int, b: int):
        """(token of the keyword, body start, body end, open-ended) of every loop statement in tokens a..b."""
        toks = self.toks
        for k in range(a, b):
            t, v, _ = toks[k]
            if t != "id" or v not in ("for", "while", "do"):
                continue
            if v == "do":
                if not (self.is_p(k + 1, "{") and (k + 1) in self.pairs):
                    continue
                be = self.pairs[k + 1]
                open_ended = False
                if self.is_id(be + 1, "while") and self.is_p(be + 2, "(") and (be + 2) in self.pairs:
                    open_ended = [x[1] for x in toks[be + 3:self.pairs[be + 2]]] in (["true"], ["1"])
                yield k, k + 2, be, open_ended
                continue
            if not (self.is_p(k + 1, "(") and (k + 1) in self.pairs) or self.is_p(k - 1, "."):
                continue
            he = self.pairs[k + 1]
            if v == "while" and self.is_p(k - 1, "}") and self.is_id(self.pairs.get(k - 1, 0) - 1, "do"):
                continue  # the tail of a do ... while
            ra, rb, _ = self.body_range(he + 1)
            if v == "for":  # no condition and no update: for (;;) and for (init; ;) (a counted loop with an exit test,
                # for (let row = 0; ; row++), adds new rows on each pass instead of rebuilding them)
                parts = self.split_semis(k + 2, he)
                open_ended = len(parts) == 3 and parts[1][0] == parts[1][1] and parts[2][0] == parts[2][1]
            else:
                open_ended = [x[1] for x in toks[k + 2:he]] in (["true"], ["1"])
            yield k, ra, rb, open_ended

    def _pushes_in(self, a: int, b: int) -> bool:
        toks = self.toks
        for k in range(a, b):
            if toks[k][0] == "id" and toks[k][1] in PUSHES and self.is_p(k - 1, ".") and self.is_p(k + 1, "("):
                return True
        return False

    def _enclosing(self, k: int):
        best = None
        for f in self.funcs:
            if f.body[0] <= k < f.body[1] and (best is None or f.body[0] >= best.body[0]):
                best = f
        return best

    def builds(self, a: int, b: int, depth: int) -> bool:
        """Whether tokens a..b run a loop that pushes into an array (directly, in a pushing callback of an array method, or
        in a module function they call, CALL_DEPTH deep)."""
        if depth > CALL_DEPTH:
            return False
        toks = self.toks
        for _, ra, rb, _ in self.loop_stmts(a, b):
            if self._pushes_in(ra, rb):
                return True
        for k in range(a, b):
            t, v, _ = toks[k]
            if t != "id" or not self.is_p(k + 1, "(") or (k + 1) not in self.pairs:
                continue
            e = self.pairs[k + 1]
            if self.is_p(k - 1, "."):
                if v in CALLBACKS and self._pushes_in(k + 2, e):
                    return True
                continue
            if v in texcost.KEYWORDS or self.is_id(k - 1, "new"):
                continue
            callee = self.resolve(v, self._enclosing(k))
            if callee is None or callee.expr:
                continue
            if callee.fid not in self.memo:
                self.memo[callee.fid] = False  # recursion guard; the result below replaces it
                self.memo[callee.fid] = self.builds(callee.body[0], callee.body[1], depth + 1)
            if self.memo[callee.fid]:
                return True
        return False

    def rebuild_loops(self) -> list[tuple[str | None, int]]:
        found = []
        for k, ra, rb, open_ended in self.loop_stmts(0, len(self.toks)):
            if open_ended and self.builds(ra, rb, 0):
                f = self._enclosing(k)
                found.append((f.name if f is not None else None, self.src.count("\n", 0, self.toks[k][2]) + 1))
        return found


def analyse(source: str) -> Cost:
    loops = tuple(_Shape(source).rebuild_loops())
    return Cost(SEARCH_PASSES * SEARCH_PASS_MS if loops else 0.0, loops)


def geometry_work(source: str) -> Cost | None:
    """The estimate for a module text, computed in a thread of its own (as texcost.texture_work); None when the text cannot
    be analysed (then no decision is taken on it)."""
    out: list[Cost | None] = []

    def job() -> None:
        try:
            out.append(analyse(source))
        except Exception:  # noqa: BLE001  a text the walker cannot read gives no estimate
            out.append(None)

    thread = threading.Thread(target=job, name="geocost")
    thread.start()
    thread.join()
    return out[0] if out else None
