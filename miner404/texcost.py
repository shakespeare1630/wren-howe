"""Static estimate of the work a generated module does to fill its DataTexture data (the module is never executed).

The validator gives a module 5 s for module evaluation plus generate(), on a server that may be busy. The modules that
come close spend that time in per-pixel loops that fill texture data: hundreds of thousands of pixels, each with dozens
of Math.exp / Math.sin calls, helper calls and blending loops. texture_work() reads the module text only:

* a first pass finds the typed arrays (Uint8Array, Float32Array, ...) that reach new THREE.DataTexture(...), directly,
  through the module's own helper functions, or copied into one that does;
* a pixel loop is a loop with a resolved trip count that stores into such an array and runs, with its enclosing loops
  and call sites, at least PIXELS_MIN times;
* what one pass of a pixel loop's body does is counted, following calls into the module's helpers and multiplying inner
  loops by their trip counts: transcendental Math calls and general powers, small integer powers, cheap Math calls,
  helper calls, other calls, allocations, element stores, arithmetic and loop iterations;
* the estimate is the sum over pixel loops of passes x the weighted operations of one pass, in estimated milliseconds
  of the validator's worker (an outer pixel loop includes the ones inside it).

Trip counts are resolved from literals, constants, parameters bound at call sites, array and object literals, values
that helpers return and typed-array lengths. A loop whose trip count is not resolved is counted at DEFAULT_TRIPS but
never makes a pixel loop, and pixel work inside it counts once. The result is a pure, deterministic function of the
text, bounded by fixed step and depth budgets (never a clock), so a replay of the same replies makes the same decisions.
"""
from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass

PIXELS_MIN = 16384  # a loop body that runs at least this often (128 x 128) and stores into a typed array is a pixel loop
DEFAULT_TRIPS = 8  # trip count of a loop whose count is not resolved
UNROLL = 16  # loops of at most this many trips (outside any other unrolled loop) are walked once per value
STEP_BUDGET = 400000  # walk steps; past it nothing more is counted (deterministic, never a clock)
CALL_DEPTH = 24  # nested helper calls followed
BLOCK_DEPTH = 90  # nested statement blocks walked
EXPR_DEPTH = 30  # nested parentheses evaluated
IF_SHARE = 0.5  # share of a branch whose condition is not known (each side of if / else)
# estimated nanoseconds per operation in the validator's hardened worker (validation-realm.js freezes the built-ins,
# which makes typed-array element stores much slower than plain JavaScript)
WEIGHTS = {"trans": 14.0, "pint": 3.0, "mcheap": 2.0, "lcall": 4.0, "meth": 12.0, "alloc": 25.0, "tstore": 40.0,
           "gstore": 40.0, "astore": 20.0, "arith": 0.8, "iters": 3.0}
TRANS = {"exp", "sin", "cos", "tan", "pow", "log", "atan", "atan2", "asin", "acos", "hypot", "cbrt", "log2", "log10",
         "sinh", "cosh", "tanh", "expm1", "log1p", "asinh", "acosh", "atanh"}
TYPED = {"Uint8Array", "Uint8ClampedArray", "Int8Array", "Uint16Array", "Int16Array", "Uint32Array", "Int32Array",
         "Float32Array", "Float64Array"}
PUNCT = sorted([">>>=", "...", "===", "!==", "**=", "<<=", ">>=", ">>>", "&&=", "||=", "??=", "=>", "==", "!=", "<=",
                ">=", "&&", "||", "??", "?.", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "**", "<<",
                ">>"], key=len, reverse=True)
STORE_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>=", ">>>=", "**="}
ARITH = {"+", "-", "*", "/", "%", "+=", "-=", "*=", "/=", "%=", "++", "--", "|", "&", "^", "<<", ">>", ">>>"}
KEYWORDS = {"if", "for", "while", "switch", "catch", "function", "return", "typeof", "new", "do", "else", "with", "in",
            "of", "const", "let", "var", "case", "throw", "delete", "void", "yield", "await", "class", "super", "this"}
REGEX_PREV_WORDS = {"return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void", "throw", "yield",
                    "await"}
NUM_RE = re.compile(r"0[xX][0-9a-fA-F_]+n?|0[bB][01_]+n?|0[oO][0-7_]+n?|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?n?")
ID_RE = re.compile(r"[A-Za-z_$][\w$]*")
SPACE = " \t\r\n\f\v\u00a0\ufeff\u2028\u2029"
KEYS = tuple(WEIGHTS)
PIXEL_KEYS = tuple("p_" + k for k in KEYS)  # the same counts, inside pixel loops only


def tokenize(src: str) -> list[tuple[str, str, int]]:
    toks: list[tuple[str, str, int]] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in SPACE:
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            toks.append(("str", src[i:j + 1], i))
            i = j + 1
            continue
        if c == "`":
            j, depth = i + 1, 0
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if depth == 0 and src[j] == "`":
                    break
                if src.startswith("${", j):
                    depth += 1
                    j += 2
                    continue
                if depth and src[j] == "{":
                    depth += 1
                elif depth and src[j] == "}":
                    depth -= 1
                j += 1
            toks.append(("str", src[i:j + 1], i))
            i = j + 1
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            m = NUM_RE.match(src, i)
            toks.append(("num", m.group(0), i))
            i = m.end()
            continue
        if c.isalpha() or c in "_$":
            m = ID_RE.match(src, i)
            if m is None:
                i += 1
                continue
            toks.append(("id", m.group(0), i))
            i = m.end()
            continue
        if c == "/":
            p = toks[-1] if toks else None
            if p is None or (p[0] == "p" and p[1] not in (")", "]", "}")) or (p[0] == "id" and p[1] in REGEX_PREV_WORDS):
                j, in_class = i + 1, False
                while j < n and src[j] != "\n":
                    if src[j] == "\\":
                        j += 2
                        continue
                    if src[j] == "[":
                        in_class = True
                    elif src[j] == "]":
                        in_class = False
                    elif src[j] == "/" and not in_class:
                        break
                    j += 1
                j += 1
                while j < n and src[j].isalnum():
                    j += 1
                toks.append(("re", src[i:j], i))
                i = j
                continue
        for p in PUNCT:
            if src.startswith(p, i):
                toks.append(("p", p, i))
                i += len(p)
                break
        else:
            toks.append(("p", c, i))
            i += 1
    return toks


def num_value(text: str) -> float | None:
    t = text.replace("_", "").rstrip("n")
    try:
        if t[:2].lower() == "0x":
            return float(int(t, 16))
        if t[:2].lower() == "0b":
            return float(int(t[2:], 2))
        if t[:2].lower() == "0o":
            return float(int(t[2:], 8))
        return float(t)
    except (ValueError, OverflowError):
        return None


class Arr:
    """An array of known length; `items` holds its elements' values when they are known (else None)."""
    __slots__ = ("n", "items")

    def __init__(self, n: int, items: list | None = None) -> None:
        self.n = n
        self.items = items


class Obj:
    """An object literal: its properties with known values."""
    __slots__ = ("props",)

    def __init__(self, props: dict) -> None:
        self.props = props


class Typed:
    """A typed array made in the module (new Uint8Array(...) and the like): n = its length when known, site = the token
    index of its `new` (which allocation it is)."""
    __slots__ = ("n", "site")

    def __init__(self, n: float | None, site: int) -> None:
        self.n = n
        self.site = site


class Unknown(Exception):
    pass


class Func:
    __slots__ = ("fid", "name", "params", "start", "end", "body", "expr", "parent")

    def __init__(self, fid, name, params, start, end, body, expr):
        self.fid, self.name, self.params, self.start, self.end, self.body, self.expr = fid, name, params, start, end, body, expr
        self.parent = None


def zero() -> dict[str, float]:
    return {k: 0.0 for k in KEYS + PIXEL_KEYS} | {"px": 0.0}


def add(into: dict[str, float], other: dict[str, float], times: float = 1.0) -> None:
    for k in into:
        into[k] += other[k] * times


def weighted(c: dict[str, float]) -> float:
    return sum(WEIGHTS[k] * c[k] for k in KEYS)


class Walker:
    def __init__(self, src: str) -> None:
        self.toks = tokenize(src)
        self.pairs = self._pairs()
        self.funcs: list[Func] = []
        self.func_at: dict[int, Func] = {}
        self._find_functions()
        self.declared: dict[int, dict[str, Func]] = {}
        for f in self.funcs:
            if f.name is not None:
                self.declared.setdefault(f.parent.fid if f.parent is not None else -1, {}).setdefault(f.name, f)
        self.active: set[int] = set()
        self.unrolling = 0
        self.steps = 0
        self.call_depth = 0
        self.block_depth = 0
        self.expr_depth = 0
        self.truncated = False
        self.returns: dict = {}
        self.texture_sites: set[int] = set()  # typed-array allocations that reach new THREE.DataTexture(...)
        self.copies: set[tuple[int, int]] = set()  # (source, target) allocations of T.set(S...) and T[i] = S[j]
        self.globals: dict = {}
        self.current: Func | None = None  # the function whose body is being walked (scope of calls in expressions)
        self.loops: list[tuple[int, float, float, str | None]] = []  # pixel loops: (token, passes, ns per pass, function)
        self.unresolved_px = 0  # loops with a typed-array store whose trip count was not resolved

    # ---------------------------------------------------------------- structure
    def _pairs(self) -> dict[int, int]:
        pairs, stack = {}, []
        for k, (t, v, _) in enumerate(self.toks):
            if t == "p" and v in ("(", "[", "{"):
                stack.append(k)
            elif t == "p" and v in (")", "]", "}") and stack:
                o = stack.pop()
                pairs[o] = k
                pairs[k] = o
        return pairs

    def is_p(self, k: int, v: str) -> bool:
        return 0 <= k < len(self.toks) and self.toks[k][0] == "p" and self.toks[k][1] == v

    def is_id(self, k: int, v: str | None = None) -> bool:
        return 0 <= k < len(self.toks) and self.toks[k][0] == "id" and (v is None or self.toks[k][1] == v)

    def _params(self, a: int, b: int) -> list[str | None]:
        out: list[str | None] = []
        k, depth, cur, first = a, 0, None, True
        while k < b:
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                if depth == 0 and first:
                    cur = None
                depth += 1
                first = False
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif t == "p" and v == "," and depth == 0:
                out.append(cur)
                cur, first = None, True
            elif first and depth == 0 and t == "id":
                cur, first = v, False
            elif not (first and t == "p" and v == "..."):
                first = False if depth == 0 and t != "p" else first
            k += 1
        if a < b:
            out.append(cur)
        return out

    def _expr_end(self, k: int) -> int:
        depth = 0
        while k < len(self.toks):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                if depth == 0:
                    return k
                depth -= 1
            elif t == "p" and v in (",", ";") and depth == 0:
                return k
            k += 1
        return k

    def _name_before(self, start: int) -> str | None:
        if (self.is_p(start - 1, "=") or self.is_p(start - 1, ":")) and self.is_id(start - 2):
            return self.toks[start - 2][1]
        return None

    def _find_functions(self) -> None:
        toks = self.toks
        for k, (t, v, _) in enumerate(toks):
            if t == "id" and v == "function":
                j = k + 1
                if self.is_p(j, "*"):
                    j += 1
                name = None
                if self.is_id(j):
                    name = toks[j][1]
                    j += 1
                if not self.is_p(j, "(") or j not in self.pairs:
                    continue
                pe = self.pairs[j]
                if not self.is_p(pe + 1, "{") or (pe + 1) not in self.pairs:
                    continue
                be = self.pairs[pe + 1]
                f = Func(len(self.funcs), name if name is not None else self._name_before(k), self._params(j + 1, pe), k,
                         be + 1, (pe + 2, be), False)
                self.funcs.append(f)
                self.func_at[k] = f
            elif t == "p" and v == "=>":
                if self.is_p(k - 1, ")") and (k - 1) in self.pairs:
                    ps = self.pairs[k - 1]
                    params = self._params(ps + 1, k - 1)
                    start = ps
                elif self.is_id(k - 1):
                    params = [toks[k - 1][1]]
                    start = k - 1
                else:
                    continue
                if self.is_id(start - 1, "async"):
                    start -= 1
                if self.is_p(k + 1, "{") and (k + 1) in self.pairs:
                    be = self.pairs[k + 1]
                    body, expr, end = (k + 2, be), False, be + 1
                else:
                    ee = self._expr_end(k + 1)
                    body, expr, end = (k + 1, ee), True, ee
                f = Func(len(self.funcs), self._name_before(start), params, start, end, body, expr)
                self.funcs.append(f)
                self.func_at[start] = f
        spans = sorted(self.funcs, key=lambda f: (f.start, -f.end))
        stack: list[Func] = []
        for f in spans:  # innermost enclosing function, by nesting of the token spans
            while stack and not (stack[-1].body[0] <= f.start and f.end <= stack[-1].body[1] + 1):
                stack.pop()
            f.parent = stack[-1] if stack else None
            stack.append(f)

    def resolve(self, name: str, where: Func | None) -> Func | None:
        f = where
        while True:
            hit = self.declared.get(f.fid if f is not None else -1, {}).get(name)
            if hit is not None:
                return hit
            if f is None:
                return None
            f = f.parent

    def split_args(self, a: int, b: int) -> list[tuple[int, int]]:
        out, depth, s = [], 0, a
        for k in range(a, b):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif t == "p" and v == "," and depth == 0:
                out.append((s, k))
                s = k + 1
        if s < b:
            out.append((s, b))
        return out

    def _count_elements(self, a: int, b: int) -> int:
        if a >= b:
            return 0
        return len(self.split_args(a, b))

    # ---------------------------------------------------------------- values (numbers, array lengths, typed arrays)
    def evaluate(self, a: int, b: int, env: dict):
        if a >= b:
            return None
        if self.expr_depth >= EXPR_DEPTH:
            return None
        self.expr_depth += 1
        try:
            return self._evaluate(a, b, env)
        except (Unknown, IndexError, KeyError, ZeroDivisionError, OverflowError, ValueError, TypeError):
            return None
        finally:
            self.expr_depth -= 1

    def _evaluate(self, a: int, b: int, env: dict):
        depth, q, c, nest = 0, None, None, 0
        for k in range(a, b):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif depth == 0 and t == "p" and v == "?":
                if q is None:
                    q = k
                else:
                    nest += 1
            elif depth == 0 and t == "p" and v == ":" and q is not None:
                if nest:
                    nest -= 1
                else:
                    c = k
                    break
        if q is not None and c is not None:
            cond = self.condition(a, q, env)
            x, y = self.evaluate(q + 1, c, env), self.evaluate(c + 1, b, env)
            if cond is True:
                return x
            if cond is False:
                return y
            if isinstance(x, float) and isinstance(y, float):
                return max(x, y)
            return None
        depth = 0
        for k in range(a, b):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif depth == 0 and t == "p" and v in ("===", "==", "!==", "!=", "<", "<=", ">", ">=", "&&", "||", "??", "!"):
                cond = self.condition(a, b, env)
                return None if cond is None else (1.0 if cond else 0.0)
        val, k = self._add(a, b, env)
        return val if k == b else None

    def condition(self, a: int, b: int, env: dict):
        depth = 0
        for k in range(a, b):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif depth == 0 and t == "p" and v in ("&&", "||", "??"):
                return None
        depth = 0
        for k in range(a, b):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif depth == 0 and t == "p" and v in ("===", "==", "!==", "!=", "<", "<=", ">", ">="):
                x, y = self.evaluate(a, k, env), self.evaluate(k + 1, b, env)
                if not (isinstance(x, float) and isinstance(y, float)):
                    return None
                return {"===": x == y, "==": x == y, "!==": x != y, "!=": x != y, "<": x < y, "<=": x <= y,
                        ">": x > y, ">=": x >= y}[v]
        neg = self.is_p(a, "!")
        val = self.evaluate(a + 1 if neg else a, b, env)
        if isinstance(val, float):
            return (val == 0) if neg else (val != 0)
        return None

    def _add(self, k, b, env):
        val, k = self._mul(k, b, env)
        while k < b and self.toks[k][0] == "p" and self.toks[k][1] in ("+", "-"):
            op = self.toks[k][1]
            rhs, k = self._mul(k + 1, b, env)
            if not (isinstance(val, float) and isinstance(rhs, float)):
                raise Unknown
            val = val + rhs if op == "+" else val - rhs
        return val, k

    def _mul(self, k, b, env):
        val, k = self._pow(k, b, env)
        while k < b and self.toks[k][0] == "p" and self.toks[k][1] in ("*", "/", "%", "|", "&", "<<", ">>", ">>>"):
            op = self.toks[k][1]
            rhs, k = self._pow(k + 1, b, env)
            if not (isinstance(val, float) and isinstance(rhs, float)):
                raise Unknown
            if op == "*":
                val = val * rhs
            elif op == "/":
                val = val / rhs
            elif op == "%":
                val = math.fmod(val, rhs)
            elif op in ("|", "&", "<<", ">>", ">>>"):
                x, y = int(val), int(rhs)
                val = float(x | y if op == "|" else x & y if op == "&" else x << (y & 31) if op == "<<" else x >> (y & 31))
        return val, k

    def _pow(self, k, b, env):
        base, k = self._unary(k, b, env)
        if k < b and self.is_p(k, "**"):
            exp, k = self._pow(k + 1, b, env)
            if not (isinstance(base, float) and isinstance(exp, float)):
                raise Unknown
            return float(base ** exp), k
        return base, k

    def _unary(self, k, b, env):
        if self.is_p(k, "-"):
            v, k = self._unary(k + 1, b, env)
            if not isinstance(v, float):
                raise Unknown
            return -v, k
        if self.is_p(k, "+"):
            return self._unary(k + 1, b, env)
        return self._postfix(k, b, env)

    def _postfix(self, k, b, env):
        t, v, _ = self.toks[k]
        if t == "num":
            val = num_value(v)
            if val is None:
                raise Unknown
            return val, k + 1
        if t == "p" and v == "(":
            e = self.pairs[k]
            if e >= b:
                raise Unknown
            self.expr_depth += 1
            try:
                if self.expr_depth >= EXPR_DEPTH:
                    raise Unknown
                val, kk = self._add(k + 1, e, env)
            finally:
                self.expr_depth -= 1
            if kk != e:
                raise Unknown
            return val, e + 1
        if t == "p" and v == "[":
            e = self.pairs[k]
            return self._member(self._array(k + 1, e, env), e + 1, b, env)
        if t == "p" and v == "{" and k in self.pairs:
            e = self.pairs[k]
            return self._object(k + 1, e, env), e + 1
        if t == "id":
            if v in ("true", "false"):
                return (1.0 if v == "true" else 0.0), k + 1
            if v == "new" and self.is_id(k + 1) and self.toks[k + 1][1] in TYPED and self.is_p(k + 2, "("):
                e = self.pairs[k + 2]
                size = self.evaluate(k + 3, e, env) if e > k + 3 else None
                return Typed(size if isinstance(size, float) and 0 <= size <= 1e9 else None, k), e + 1
            if v == "Math" and self.is_p(k + 1, ".") and self.is_id(k + 2):
                fn = self.toks[k + 2][1]
                if fn == "PI" and not self.is_p(k + 3, "("):
                    return math.pi, k + 3
                if self.is_p(k + 3, "("):
                    e = self.pairs[k + 3]
                    args = [self.evaluate(x, y, env) for x, y in self.split_args(k + 4, e)]
                    if not args or any(not isinstance(x, float) for x in args):
                        raise Unknown
                    table = {"floor": math.floor, "ceil": math.ceil, "round": lambda x: math.floor(x + 0.5),
                             "max": max, "min": min, "sqrt": math.sqrt, "abs": abs, "trunc": math.trunc,
                             "pow": lambda x, y: x ** y}
                    if fn not in table:
                        raise Unknown
                    return float(table[fn](*args)), e + 1
                raise Unknown
            if v in env:
                val = env[v]
                if val is None or self.is_p(k + 1, "("):
                    raise Unknown
                return self._member(val, k + 1, b, env)
            if self.is_p(k + 1, "(") and (k + 1) in self.pairs and not self.is_p(k - 1, "."):
                callee = self.resolve(v, self.current)
                if callee is not None:
                    e = self.pairs[k + 1]
                    args = [self.evaluate(x, y, env) for x, y in self.split_args(k + 2, e)]
                    val = self.return_value(callee, args)
                    if val is None:
                        raise Unknown
                    return self._member(val, e + 1, b, env)
            raise Unknown
        raise Unknown

    def _array(self, a: int, b: int, env: dict) -> Arr:
        spans = self.split_args(a, b) if a < b else []
        if len(spans) > 64 or any(self.is_p(x, "...") for x, _ in spans):
            return Arr(len(spans))
        items = []
        for x, y in spans:
            val = self.evaluate(x, y, env)
            items.append(val if isinstance(val, (float, Arr, Obj)) else None)
        return Arr(len(spans), items)

    def _object(self, a: int, b: int, env: dict) -> Obj:
        props = {}
        for x, y in (self.split_args(a, b) if a < b else []):
            t, v, _ = self.toks[x]
            if t in ("id", "str", "num") and self.is_p(x + 1, ":"):
                key = v.strip("\"'") if t == "str" else v
                val = self.evaluate(x + 2, y, env)
                props[key] = val if isinstance(val, (float, Arr, Obj)) else None
            elif t == "id" and x + 1 == y:
                val = env.get(v)
                props[v] = val if isinstance(val, (float, Arr, Obj)) else None
        return Obj(props)

    def _member(self, val, k: int, b: int, env: dict):
        """val followed by .name / [index] accesses from token k: (value, next token)."""
        while k < b:
            if self.is_p(k, ".") and self.is_id(k + 1):
                name = self.toks[k + 1][1]
                if name == "length" and isinstance(val, Arr):
                    val = float(val.n)
                elif name == "length" and isinstance(val, Typed) and val.n is not None:
                    val = val.n
                elif isinstance(val, Obj) and name in val.props and val.props[name] is not None:
                    val = val.props[name]
                else:
                    raise Unknown
                k += 2
            elif self.is_p(k, "[") and k in self.pairs and isinstance(val, Arr) and val.items is not None:
                e = self.pairs[k]
                i = self.evaluate(k + 1, e, env)
                if not isinstance(i, float) or i != int(i) or not 0 <= i < len(val.items) or val.items[int(i)] is None:
                    raise Unknown
                val = val.items[int(i)]
                k = e + 1
            elif self.is_p(k, ".") or self.is_p(k, "[") or self.is_p(k, "(") or self.is_p(k, "?."):
                raise Unknown
            else:
                break
        return val, k

    def return_value(self, f: Func, args: list):
        """The value a helper returns when its top-level return gives a number, an array or an object that the
        parameters and its own top-level declarations determine (else None)."""
        if f.fid in self.active or self.call_depth >= CALL_DEPTH or self.expr_depth + 4 >= EXPR_DEPTH:
            return None
        key = (f.fid, tuple(a if isinstance(a, float) else None for a in args))
        if all(a is None or isinstance(a, float) for a in args) and key in self.returns:
            return self.returns[key]
        env = dict(self.globals)
        for i, p in enumerate(f.params):
            if p is not None:
                env[p] = args[i] if i < len(args) and isinstance(args[i], (float, Arr, Obj, Typed)) else None
        saved, self.current = self.current, f
        self.active.add(f.fid)
        self.call_depth += 1
        self.expr_depth += 4
        found = None
        try:
            if f.expr:
                found = self.evaluate(f.body[0], f.body[1], env)
            else:
                k, b = f.body
                while k < b:
                    g = self.func_at.get(k)
                    if g is not None:
                        k = max(g.end, k + 1)
                        continue
                    t, v, _ = self.toks[k]
                    if t == "id" and v in ("const", "let", "var") and self.is_id(k + 1):
                        self._declare(k + 1, b, env)
                    elif t == "id" and v == "return":
                        found = self.evaluate(k + 1, self._plain_end(k + 1) - (1 if self.is_p(self._plain_end(k + 1) - 1, ";") else 0), env)
                        break
                    elif t == "p" and v == "{" and k in self.pairs:
                        k = self.pairs[k] + 1
                        continue
                    k += 1
        finally:
            self.expr_depth -= 4
            self.call_depth -= 1
            self.active.discard(f.fid)
            self.current = saved
        found = found if isinstance(found, (float, Arr, Obj)) else None
        if all(a is None or isinstance(a, float) for a in args):
            self.returns[key] = found
        return found

    # ---------------------------------------------------------------- the walk
    def stmt_end(self, k: int) -> int:
        """End (exclusive) of the statement that starts at k."""
        if self.is_p(k, "{") and k in self.pairs:
            return self.pairs[k] + 1
        if (self.is_id(k, "for") or self.is_id(k, "while") or self.is_id(k, "if")) and (k + 1) in self.pairs:
            pe = self.pairs[k + 1]
            e = self.stmt_end(pe + 1) if self.block_depth < BLOCK_DEPTH else self._plain_end(pe + 1)
            if self.is_id(k, "if") and self.is_id(e, "else"):
                e = self.stmt_end(e + 1) if self.block_depth < BLOCK_DEPTH else self._plain_end(e + 1)
            return e
        return self._plain_end(k)

    def _plain_end(self, k: int) -> int:
        depth = 0
        while k < len(self.toks):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                if depth == 0:
                    return k
                depth -= 1
            elif t == "p" and v == ";" and depth == 0:
                return k + 1
            k += 1
        return k

    def body_range(self, bs: int) -> tuple[int, int, int]:
        """(first, end, next) token indexes of the loop or branch body that starts at bs."""
        if self.is_p(bs, "{") and bs in self.pairs:
            return bs + 1, self.pairs[bs], self.pairs[bs] + 1
        se = self.stmt_end(bs)
        return bs, se, se

    def loop_trips(self, ha: int, hb: int, env: dict, body_env: dict):
        """(trips or None, (var, start, step) or None) of `for (header)`; binds the loop variable in body_env."""
        parts = self.split_semis(ha, hb)
        if len(parts) == 1:  # for-of / for-in
            k = ha
            if self.is_id(k) and self.toks[k][1] in ("const", "let", "var"):
                k += 1
            if (self.is_p(k, "[") or self.is_p(k, "{")) and k in self.pairs:
                k = self.pairs[k] + 1
            elif self.is_id(k):
                body_env[self.toks[k][1]] = None
                k += 1
            if self.is_id(k, "of"):
                val = self.evaluate(k + 1, hb, env)
                if isinstance(val, Arr):
                    name = self.toks[k - 1][1] if self.is_id(k - 1) else None
                    if name is not None and val.items is not None:
                        return val.n, ("of", name, val.items)
                    return val.n, None
            return None, None
        if len(parts) != 3:
            return None, None
        (ia, ib), (ca, cb), (ua, ub) = parts
        k = ia
        if self.is_id(k) and self.toks[k][1] in ("let", "var", "const"):
            k += 1
        if not self.is_id(k) or not self.is_p(k + 1, "="):
            return None, None
        var = self.toks[k][1]
        decls = self.split_args(k, ib)
        start = self.evaluate(k + 2, decls[0][1], env)
        local = dict(env)
        for x, y in decls[1:]:  # further declarations: let i = 0, n = 10
            if self.is_id(x) and self.is_p(x + 1, "="):
                v2 = self.evaluate(x + 2, y, local)
                body_env[self.toks[x][1]] = v2 if isinstance(v2, float) else None
                local[self.toks[x][1]] = body_env[self.toks[x][1]]
        body_env[var] = None
        cend = cb
        depth = 0
        for j in range(ca, cb):
            t, v, _ = self.toks[j]
            if t == "p" and v in ("(", "["):
                depth += 1
            elif t == "p" and v in (")", "]"):
                depth -= 1
            elif t == "p" and v in ("&&", "||") and depth == 0:
                cend = j
                break
        op, bound = None, None
        if self.is_id(ca, var) and ca + 1 < cend and self.toks[ca + 1][1] in ("<", "<=", ">", ">="):
            op = self.toks[ca + 1][1]
            bound = self.evaluate(ca + 2, cend, local)
        else:
            for j in range(ca, cend):
                if self.toks[j][0] == "p" and self.toks[j][1] in ("<", "<=", ">", ">=") and self.is_id(j + 1, var) and j + 2 == cend:
                    op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[self.toks[j][1]]
                    bound = self.evaluate(ca, j, local)
            if op is None:
                return None, None
        u = [self.toks[j][1] for j in range(ua, ub)]
        step = None
        if u in ([var, "++"], ["++", var]):
            step = 1.0
        elif u in ([var, "--"], ["--", var]):
            step = -1.0
        elif len(u) >= 3 and u[0] == var and u[1] in ("+=", "-="):
            sv = self.evaluate(ua + 2, ub, local)
            if isinstance(sv, float):
                step = sv if u[1] == "+=" else -sv
        elif len(u) >= 5 and u[0] == var and u[1] == "=" and u[2] == var and u[3] in ("+", "-"):
            sv = self.evaluate(ua + 4, ub, local)
            if isinstance(sv, float):
                step = sv if u[3] == "+" else -sv
        elif len(u) >= 3 and u[0] == var and u[1] == "*=":
            sv = self.evaluate(ua + 2, ub, local)
            if isinstance(sv, float) and isinstance(start, float) and isinstance(bound, float) and sv > 1 and start > 0 < bound:
                return max(0, int(math.ceil(math.log(bound / start) / math.log(sv) - 1e-9))), None
            return None, None
        if not all(isinstance(x, float) for x in (start, bound, step)) or step == 0:
            return None, None
        trips = None
        if step > 0 and op in ("<", "<="):
            span = bound - start
            trips = max(0, int(math.ceil(span / step - 1e-9))) if op == "<" else max(0, int(math.floor(span / step + 1e-9)) + 1)
        elif step < 0 and op in (">", ">="):
            span = start - bound
            trips = max(0, int(math.ceil(span / -step - 1e-9))) if op == ">" else max(0, int(math.floor(span / -step + 1e-9)) + 1)
        if trips is None or trips > 1e9:
            return None, None
        return trips, ("range", var, start, step)

    def split_semis(self, a: int, b: int) -> list[tuple[int, int]]:
        parts, depth, s = [], 0, a
        for k in range(a, b):
            t, v, _ = self.toks[k]
            if t == "p" and v in ("(", "[", "{"):
                depth += 1
            elif t == "p" and v in (")", "]", "}"):
                depth -= 1
            elif t == "p" and v == ";" and depth == 0:
                parts.append((s, k))
                s = k + 1
        parts.append((s, b))
        return parts

    def grown(self, name: str, a: int, b: int) -> bool:
        for k in range(a, min(b, len(self.toks) - 3)):
            if self.is_id(k, name) and self.is_p(k + 1, "."):
                if self.is_id(k + 2) and self.toks[k + 2][1] in ("push", "unshift", "splice", "pop", "shift"):
                    return True
                if self.is_id(k + 2, "length") and self.is_p(k + 3, "="):
                    return True
        return False

    def callback_runs(self, fstart: int, env: dict) -> int:
        """How many times an inline callback runs: the length of a known array it maps over, else 1."""
        k = fstart - 1
        while k >= 0 and not (self.is_p(k, "(") and self.pairs.get(k, -1) >= fstart):
            k -= 1
        if k < 3 or not self.is_id(k - 1):
            return 1
        method = self.toks[k - 1][1]
        if method in ("map", "forEach", "filter", "reduce", "some", "every", "find", "findIndex", "flatMap") and self.is_p(k - 2, "."):
            if self.is_id(k - 3) and not self.is_p(k - 4, "."):
                val = env.get(self.toks[k - 3][1])
                if isinstance(val, Arr):
                    return val.n
            if self.is_p(k - 3, "]") and (k - 3) in self.pairs:
                return self._count_elements(self.pairs[k - 3] + 1, k - 3)
            return 1
        if method == "from" and self.is_p(k - 2, ".") and self.is_id(k - 3, "Array"):
            if self.is_p(k + 1, "{") and self.is_id(k + 2, "length") and self.is_p(k + 3, ":") and (k + 1) in self.pairs:
                val = self.evaluate(k + 4, self.pairs[k + 1], env)
                if isinstance(val, float) and 0 <= val <= 1e7:
                    return int(val)
        return 1

    def cost_func(self, f: Func, args: list, env: dict, runs: float) -> dict[str, float]:
        if f.fid in self.active or self.call_depth >= CALL_DEPTH:
            return zero()
        bound = dict(env)
        for i, p in enumerate(f.params):
            if p is not None:
                bound[p] = args[i] if i < len(args) else None
        self.active.add(f.fid)
        self.call_depth += 1
        saved, self.current = self.current, f
        try:
            return self.cost_range(f.body[0], f.body[1], bound, f, runs)
        finally:
            self.current = saved
            self.call_depth -= 1
            self.active.discard(f.fid)

    def cost_range(self, a: int, b: int, env: dict, func: Func | None, runs: float) -> dict[str, float]:
        """What one pass over tokens a..b costs; `runs` = how often this pass runs in one generate()."""
        c = zero()
        self.steps += 1
        if self.steps > STEP_BUDGET or self.block_depth >= BLOCK_DEPTH:
            self.truncated = True
            return c
        self.block_depth += 1
        try:
            self._walk(a, b, dict(env), func, runs, c)
        finally:
            self.block_depth -= 1
        return c

    def _walk(self, a: int, b: int, env: dict, func: Func | None, runs: float, c: dict[str, float]) -> None:
        toks = self.toks
        k = a
        while k < b:
            t, v, _ = toks[k]
            f = self.func_at.get(k)
            if f is not None and f.end <= b + 1:
                if self.is_p(k - 1, "(") or self.is_p(k - 1, ","):  # an inline callback: runs as often as it maps
                    m = self.callback_runs(k, env)
                    add(c, self.cost_func(f, [None] * len(f.params), env, runs * m), m)
                k = max(f.end, k + 1)
                continue
            if t == "id" and v in ("const", "let", "var") and self.is_id(k + 1):
                self._declare(k + 1, b, env)
                k += 1
                continue
            if t == "id" and self.is_p(k + 1, "=") and v in env and k > 0 and toks[k - 1][0] == "p" and toks[k - 1][1] in (";", "{", "}", ")"):
                e = self._expr_end(k + 2)  # a plain reassignment: the new value, or unknown
                val = self.evaluate(k + 2, e, env)
                env[v] = val if isinstance(val, (float, Arr, Obj, Typed)) else None
                k += 2
                continue
            if t == "id" and v == "for" and self.is_p(k + 1, "(") and (k + 1) in self.pairs:
                k = self._for(k, env, func, runs, c)
                continue
            if t == "id" and v == "while" and self.is_p(k + 1, "(") and (k + 1) in self.pairs:
                he = self.pairs[k + 1]
                ra, rb, nxt = self.body_range(he + 1)
                self._loop(k, ra, rb, dict(env), func, runs, DEFAULT_TRIPS, False, c)
                k = nxt
                continue
            if t == "id" and v == "do" and self.is_p(k + 1, "{") and (k + 1) in self.pairs:
                be = self.pairs[k + 1]
                self._loop(k, k + 2, be, dict(env), func, runs, DEFAULT_TRIPS, False, c)
                k = be + 1
                continue
            if t == "id" and v == "if" and self.is_p(k + 1, "(") and (k + 1) in self.pairs:
                k = self._if(k, env, func, runs, c)
                continue
            if t == "id" and self.is_p(k + 1, "(") and v not in KEYWORDS and (k + 1) in self.pairs:
                self._call(k, env, func, runs, c)
                k += 1
                continue
            if t == "p":
                if v in ARITH:
                    c["arith"] += 1
                elif v in ("**", "**="):
                    nxt = toks[k + 1] if k + 1 < len(toks) else None
                    small = nxt is not None and nxt[0] == "num" and num_value(nxt[1]) in (2.0, 3.0, 4.0)
                    c["pint" if small else "trans"] += 1
                elif v == "[" and k > 0:
                    pt, pv, _ = toks[k - 1]
                    if (pt == "p" and pv not in (")", "]", "}")) or (pt == "id" and pv in ("return", "of", "in", "yield")):
                        c["alloc"] += 1
                    elif pt == "id" and k in self.pairs:
                        e = self.pairs[k]
                        if e + 1 < len(toks) and toks[e + 1][0] == "p" and toks[e + 1][1] in STORE_OPS:
                            val = env.get(pv)
                            if isinstance(val, Typed):
                                c["tstore" if val.site in self.texture_sites else "gstore"] += 1
                                source = env.get(toks[e + 2][1]) if self.is_id(e + 2) and self.is_p(e + 3, "[") else None
                                if isinstance(source, Typed):
                                    self.copies.add((source.site, val.site))
                            elif not isinstance(val, Arr) and not self.is_p(k - 2, "."):
                                c["astore"] += 1
                elif v == "{" and k > 0:
                    pt, pv, _ = toks[k - 1]
                    if (pt == "p" and pv in ("=", "(", ",", ":", "?", "[")) or (pt == "id" and pv == "return"):
                        c["alloc"] += 1
            k += 1

    def _declare(self, k: int, b: int, env: dict) -> None:
        """Binds every declarator of `const|let|var a = x, b, c = y` that starts at token k (values or unknown)."""
        while self.is_id(k) and k < b:
            name = self.toks[k][1]
            if self.is_p(k + 1, "="):
                e = self._expr_end(k + 2)
                if self.is_p(k + 2, "[") and self.pairs.get(k + 2) == e - 1:
                    env[name] = None if self.grown(name, e, b) else Arr(self._count_elements(k + 3, e - 1))
                else:
                    val = self.evaluate(k + 2, e, env)
                    env[name] = val if isinstance(val, (float, Arr, Obj, Typed)) else None
            else:
                env[name] = None
                e = k + 1
            if not self.is_p(e, ","):
                return
            k = e + 1

    def _call(self, k: int, env: dict, func: Func | None, runs: float, c: dict[str, float]) -> None:
        toks = self.toks
        v = toks[k][1]
        e = self.pairs[k + 1]
        if self.is_p(k - 1, "."):
            recv = toks[k - 2][1] if k >= 2 else ""
            if recv == "Math" and not self.is_p(k - 3, "."):
                c["trans" if v in TRANS else "mcheap"] += 1
            elif self.is_id(k - 2, "THREE") and self.is_id(k - 3, "new"):
                c["alloc"] += 1
                if v == "DataTexture":
                    spans = self.split_args(k + 2, e)
                    data = self.evaluate(*spans[0], env) if spans else None
                    if isinstance(data, Typed):
                        self.texture_sites.add(data.site)
            elif v == "set" and isinstance(env.get(recv), Typed) and not self.is_p(k - 3, "."):
                c["tstore" if env[recv].site in self.texture_sites else "gstore"] += 1
                source = env.get(toks[k + 2][1]) if self.is_id(k + 2) else None
                if isinstance(source, Typed):
                    self.copies.add((source.site, env[recv].site))
            else:
                c["meth"] += 1
            return
        if self.is_id(k - 1, "new"):
            c["alloc"] += 1
            return
        callee = self.resolve(v, func)
        if callee is None or callee.fid in self.active:
            c["meth"] += 1
            return
        args = [self.evaluate(x, y, env) for x, y in self.split_args(k + 2, e)]
        args = [x if isinstance(x, (float, Arr, Obj, Typed)) else None for x in args]
        add(c, self.cost_func(callee, args, env, runs))
        c["lcall"] += 1

    def _for(self, k: int, env: dict, func: Func | None, runs: float, c: dict[str, float]) -> int:
        he = self.pairs[k + 1]
        body_env = dict(env)
        trips, loop = self.loop_trips(k + 2, he, env, body_env)
        resolved = trips is not None
        ra, rb, nxt = self.body_range(he + 1)
        if loop is not None and trips <= UNROLL and self.unrolling == 0 and self.steps < STEP_BUDGET:
            whole = zero()
            self.unrolling += 1
            try:
                for i in range(trips):
                    if loop[0] == "range":
                        body_env[loop[1]] = loop[2] + i * loop[3]
                    else:
                        item = loop[2][i]
                        body_env[loop[1]] = item if isinstance(item, (float, Arr, Obj)) else None
                    add(whole, self.cost_range(ra, rb, body_env, func, runs))
            finally:
                self.unrolling -= 1
            whole["iters"] += trips
            self._settle(k, whole, 1, runs, trips, c)
            return nxt
        self._loop(k, ra, rb, body_env, func, runs, trips if resolved else DEFAULT_TRIPS, resolved, c)
        return nxt

    def _loop(self, k: int, ra: int, rb: int, body_env: dict, func: Func | None, runs: float, trips: int,
              resolved: bool, c: dict[str, float]) -> None:
        # `runs` counts resolved trip counts only: an unresolved loop neither makes a pixel loop nor multiplies the pixel
        # work inside it (a shape painted in a loop of unknown length counts once)
        one = self.cost_range(ra, rb, body_env, func, runs * (trips if resolved else 1))
        one["iters"] += 1
        if not resolved and one["tstore"] > 0:
            self.unresolved_px += 1
        self._settle(k, one, trips, runs, trips, c, resolved)

    def _settle(self, k: int, body: dict[str, float], times: int, runs: float, trips: int, c: dict[str, float],
                resolved: bool = True) -> None:
        """Adds `times` x `body` to c (the pixel counts once only when the trip count is not resolved). A loop with a
        resolved trip count whose body stores into a typed array and runs at least PIXELS_MIN times in all is a pixel
        loop: its whole weighted cost counts as pixel work (the pixel work of loops inside it included)."""
        passes = runs * trips
        if not resolved:
            for key in KEYS:
                c[key] += body[key] * times
                c["p_" + key] += body["p_" + key]
            c["px"] += body["px"]
            return
        if passes >= PIXELS_MIN and body["tstore"] > 0:
            self.loops.append((k, passes, weighted(body) * times / max(1, trips),
                               self.current.name if self.current is not None else None))
            for key in KEYS:  # the whole loop is pixel work, pixel loops inside it included
                c[key] += body[key] * times
                c["p_" + key] += body[key] * times
            c["px"] += trips
            return
        add(c, body, times)

    def _if(self, k: int, env: dict, func: Func | None, runs: float, c: dict[str, float]) -> int:
        ce = self.pairs[k + 1]
        cond = self.condition(k + 2, ce, env)
        add(c, self.cost_range(k + 2, ce, env, func, runs))
        ta, tb, te = self.body_range(ce + 1)
        share = 1.0 if cond is True else 0.0 if cond is False else IF_SHARE
        if share:
            add(c, self.cost_range(ta, tb, env, func, runs * share), share)
        nxt = te
        if self.is_id(te, "else"):
            ea, eb, ee = self.body_range(te + 1)
            other = 1.0 - share if cond is not None else IF_SHARE
            if self.is_id(te + 1, "if"):  # else if: walk it as a statement
                ea, eb = te + 1, ee
            if other:
                add(c, self.cost_range(ea, eb, env, func, runs * other), other)
            nxt = ee
        return nxt

    def top(self) -> Func | None:
        for name in ("generate", "__asset404"):
            for f in self.funcs:
                if f.name == name and f.parent is None:
                    return f
        return None

    def top_env(self) -> dict:
        env: dict = {}
        k, n = 0, len(self.toks)
        while k < n:
            f = self.func_at.get(k)
            if f is not None:
                k = max(f.end, k + 1)
                continue
            t, v, _ = self.toks[k]
            if t == "id" and v in ("const", "let", "var") and self.is_id(k + 1):
                self._declare(k + 1, n, env)
                k += 1
                continue
            if t == "p" and v == "{" and k in self.pairs:
                k = self.pairs[k] + 1
                continue
            k += 1
        return env


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")
LIMIT_MS = 4000.0  # estimates at or above this are too slow to ship unchanged


@dataclass(frozen=True)
class Work:
    """The estimate (ms) and the pixel loops behind it: (function name, passes per generate(), estimated ms)."""
    ms: float
    loops: tuple[tuple[str | None, float, float], ...]

    def heaviest(self, count: int) -> list[tuple[str | None, int]]:
        """Up to `count` functions with the most pixel work, heaviest first: (name, passes of its largest pixel loop)."""
        total: dict[str | None, float] = {}
        passes: dict[str | None, float] = {}
        for name, runs, ms in self.loops:
            total[name] = total.get(name, 0.0) + ms
            passes[name] = max(passes.get(name, 0.0), runs)
        order = sorted(total, key=lambda name: (-total[name], name or ""))
        return [(name, int(passes[name])) for name in order[:count]]


def analyse(source: str) -> Work:
    match = _EXPORT.search(source)
    src = source if match is None else source[:match.start()] + "function generate(" + source[match.end():]
    walker = Walker(src)
    top = walker.top()
    if top is None:
        return Work(0.0, ())
    walker.globals = walker.top_env()
    walker.cost_func(top, [None] * len(top.params), walker.globals, 1.0)  # first pass: which arrays are texture data
    sites = set(walker.texture_sites)
    grew = True
    while grew:  # an array copied into texture data is texture data too
        grew = False
        for source_site, target_site in sorted(walker.copies):
            if target_site in sites and source_site not in sites:
                sites.add(source_site)
                grew = True
    walker = Walker(src)
    walker.texture_sites = sites
    walker.globals = walker.top_env()
    top = walker.top()
    c = walker.cost_func(top, [None] * len(top.params), walker.globals, 1.0)
    ms = sum(WEIGHTS[k] * c["p_" + k] for k in KEYS) / 1e6
    return Work(ms, tuple((name, passes, passes * ns / 1e6) for _, passes, ns, name in walker.loops))


def texture_work(source: str) -> Work | None:
    """The estimate for a module text, computed in a thread of its own so that the Python stack depth never depends on
    the caller; None when the text cannot be analysed (then no decision is taken on it)."""
    out: list[Work | None] = []

    def job() -> None:
        try:
            out.append(analyse(source))
        except Exception:  # noqa: BLE001  a text the walker cannot read gives no estimate
            out.append(None)

    thread = threading.Thread(target=job, name="texcost")
    thread.start()
    thread.join()
    return out[0] if out else None
