"""Mechanical fixes of a model-written module before its first render: four rule breaks the static checks reject and that
need no model call to mend.

1. Edit marker lines. A line holding only a SEARCH/REPLACE marker (`<<<<<<< SEARCH`, `=======`, `>>>>>>> REPLACE`, 5 to 9
   marks) that an edit left in the code is removed. The result is kept only if it still scans and its brackets still
   balance; the renderer's own checks then decide, as for any module.
2. A forbidden identifier that the module declares itself (`const window = ...`, a parameter, a function name) is
   renamed to `<name>_` (or the first free `<name>_<n>`) wherever it is a name. Property names (`x.window`) and object
   keys (`{ window: 1 }`) are left alone. Nothing is renamed when an occurrence is ambiguous (a shorthand property, a
   destructured key, a getter or setter, a method name) or when the module only reads the global.
3. `THREE.<X>` where X is not an allowed THREE member, when every use of it in the module is a truth test (an `if` or
   `while` condition made of `!`, `&&` and `||`, the test of `?:`, the operand of `!`, a statement `THREE.X && ...`),
   becomes `false`: the guarded code is skipped, as THREE offers no such member. Any other use leaves it as it is.
4. Garbled number and name tokens, each a syntax error as written (so valid code never has one): a number holding
   non-ASCII decimal digits (`.২৬`, `1.１７５`) gets the ASCII digits; a number word right after a decimal point that
   ends a number or starts one where no member access can be (`0. eighty`, `. forty`, `-. seventy`, `0. treinta`,
   `. eighteenth`; same line) becomes its digits (`0.80`, `.40`, `-.70`, `0.30`, `.18`), and so does an upper-case Roman
   numeral from I to XCIX at those places (`. XVI` -> `.16`, `-. XVII` -> `-.17`); two plain names one space apart
   on one line whose join is a name the module uses elsewhere are joined (`opt icDark` -> `opticDark`); a hex number
   split by one space into six digits is joined (`0xeee ee9` -> `0xeeeee9`). The result is kept only if it still scans.

The work is token-level (powfix's scanner): strings, template literals, comments and regular expressions are never
changed, and a module none of the four applies to comes back byte-identical. Any failure returns the module unchanged.
"""
from __future__ import annotations

import re
import unicodedata

from .powfix import _WORD, _tokens

# render-service validator: identifiers.js FORBIDDEN_IDENTIFIERS and threeAllowlist.js THREE_ALLOWED
FORBIDDEN = frozenset((
    "Atomics", "Date", "FinalizationRegistry", "Function", "HTMLCanvasElement", "OffscreenCanvas", "Proxy", "Reflect",
    "SharedArrayBuffer", "WeakRef", "WebSocket", "Worker", "XMLHttpRequest", "crypto", "document", "eval", "fetch",
    "global", "globalThis", "indexedDB", "localStorage", "module", "navigator", "performance", "process",
    "queueMicrotask", "require", "self", "sessionStorage", "setImmediate", "setInterval", "setTimeout", "window"))
THREE_ALLOWED = frozenset((
    "AdditiveBlending", "ArcCurve", "BackSide", "Box2", "Box3", "BoxGeometry", "BufferAttribute", "BufferGeometry",
    "CapsuleGeometry", "CatmullRomCurve3", "CircleGeometry", "ClampToEdgeWrapping", "Color", "ConeGeometry",
    "CubicBezierCurve", "CubicBezierCurve3", "Curve", "CurvePath", "CylinderGeometry", "Cylindrical", "DataTexture",
    "DodecahedronGeometry", "DoubleSide", "DynamicDrawUsage", "EdgesGeometry", "EllipseCurve", "Euler", "ExtrudeGeometry",
    "Float32BufferAttribute", "FloatType", "FrontSide", "Group", "HalfFloatType", "IcosahedronGeometry", "InstancedMesh",
    "Int16BufferAttribute", "Int32BufferAttribute", "Int8BufferAttribute", "InterleavedBuffer",
    "InterleavedBufferAttribute", "LatheGeometry", "Line", "Line3", "LineBasicMaterial", "LineCurve", "LineCurve3",
    "LineDashedMaterial", "LineSegments", "LinearFilter", "LinearMipmapLinearFilter", "LinearMipmapNearestFilter",
    "LinearSRGBColorSpace", "LuminanceFormat", "MathUtils", "Matrix3", "Matrix4", "Mesh", "MeshBasicMaterial",
    "MeshPhysicalMaterial", "MeshStandardMaterial", "MirroredRepeatWrapping", "MultiplyBlending", "NearestFilter",
    "NearestMipmapLinearFilter", "NearestMipmapNearestFilter", "NoBlending", "NoColorSpace", "NormalBlending", "Object3D",
    "OctahedronGeometry", "Path", "Plane", "PlaneGeometry", "Points", "PointsMaterial", "PolyhedronGeometry",
    "QuadraticBezierCurve", "QuadraticBezierCurve3", "Quaternion", "RGBAFormat", "RGBFormat", "RGFormat", "Ray",
    "RedFormat", "RepeatWrapping", "RingGeometry", "SRGBColorSpace", "Shape", "ShapeGeometry", "Sphere", "SphereGeometry",
    "Spherical", "SplineCurve", "StaticDrawUsage", "StreamDrawUsage", "SubtractiveBlending", "TetrahedronGeometry",
    "TorusGeometry", "TorusKnotGeometry", "Triangle", "TubeGeometry", "Uint16BufferAttribute", "Uint32BufferAttribute",
    "Uint8BufferAttribute", "UnsignedByteType", "Vector2", "Vector3", "Vector4", "WireframeGeometry"))

_MARKER_LINE = re.compile(r"^[ \t]*(?:<{5,9}(?:[ \t]*SEARCH)?|={5,9}|>{5,9}(?:[ \t]*REPLACE)?)[ \t]*\r?$", re.M)
_FORBIDDEN_WORD = re.compile(r"(?<![\w$])(?:" + "|".join(sorted(FORBIDDEN)) + r")(?![\w$])")
_THREE_MEMBER = re.compile(r"(?<![\w$.])THREE\s*\.\s*([A-Za-z_$][\w$]*)")
_OPEN = {"(": ")", "[": "]", "{": "}", "?.(": ")", "?.[": "]"}
_CLOSE = {")", "]", "}"}
_DECLARE = {"const", "let", "var", "function", "class"}
_ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "**=", "<<=", ">>=", ">>>=", "&=", "|=", "^=", "&&=", "||=", "??="}
_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
             "twelfth")
_SPANISH = ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez")
_SPANISH_TENS = ("veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
NUMBER_WORDS = {
    **{word: str(n) for n, word in enumerate(_ONES)},
    **{word: str(20 + 10 * n) for n, word in enumerate(_TENS)},
    **{word: str(n + 1) for n, word in enumerate(_ORDINALS)},
    **{word + "th": str(n) for n, word in enumerate(_ONES) if n >= 13},
    **{word[:-1] + "ieth": str(20 + 10 * n) for n, word in enumerate(_TENS)},
    **{word: str(n) for n, word in enumerate(_SPANISH)},
    **{word: str(20 + 10 * n) for n, word in enumerate(_SPANISH_TENS)},
}
# an upper-case Roman numeral from I to XCIX standing where a number's digits belong (`. XVI` -> `.16`, `-. XVII` -> `-.17`);
# used at exactly the places number words are
_ROMAN = re.compile(r"(?=[IVXLC])(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
_ROMAN_VALUE = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _roman(word: str) -> str | None:
    """The digits of an upper-case Roman numeral from 1 to 99, else None."""
    if not _ROMAN.fullmatch(word):
        return None
    total = peak = 0
    for ch in reversed(word):
        value = _ROMAN_VALUE[ch]
        total += -value if value < peak else value
        peak = max(peak, value)
    return str(total) if 1 <= total <= 99 else None
# tokens after which an expression starts, so a `.` that follows them cannot be a member access
_EXPRESSION_BEFORE = frozenset((
    "(", "[", "{", ",", ";", ":", "?", "=>", "...", "?.(", "?.[", "+", "-", "*", "/", "%", "**", "<", ">", "<=", ">=", "==",
    "!=", "===", "!==", "&&", "||", "??", "!", "~", "&", "|", "^", "<<", ">>", ">>>", "return", "typeof", "void",
    "delete", "case", "throw", "in", "instanceof", "else", "do", *_ASSIGN))
# names that may stand next to another name in valid code (keywords, contextual keywords, literals)
_NOT_PLAIN = frozenset("""break case catch class const continue debugger default delete do else enum export extends
finally for function if import in instanceof new return super switch this throw try typeof var void while with yield let
static async await of get set as from target meta implements interface package private protected public true false null
undefined""".split())
_HEX_TAIL = re.compile(r"[0-9a-fA-F]+")
# cheap text checks that every place rule 4 edits passes (so a module without a hit is not scanned at all)
_NON_ASCII_DIGIT = re.compile(r"(?![0-9])\d")
_DOT_NUMBER_WORD = re.compile(r"\.[ \t]*(?:" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")(?![\w$\u0080-\uffff])")
_DOT_ROMAN = re.compile(r"\.[ \t]*(?=[IVXLC])(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})(?![\w$\u0080-\uffff])")
_HEX_SPLIT = re.compile(r"0[xX][0-9a-fA-F_]+n? [0-9a-fA-F]")
_NAME_PAIR = re.compile(r"(?<![\w$\u0080-\uffff])([A-Za-z_$\u0080-\uffff][\w$\u0080-\uffff]*)(?= ([A-Za-z_$\u0080-\uffff][\w$\u0080-\uffff]*))")


def fix_module(source: str) -> str:
    """The module with the four fixes above applied where they apply; the module unchanged on any doubt or failure."""
    try:
        out = _strip_markers(source)
        out = _rename_forbidden(out)
        out = _false_guards(out)
        out = _fix_tokens(out)
        return out if out == source or _tokens(out) is not None else source
    except Exception:  # noqa: BLE001  a fix must never cost a module
        return source


# ---------------------------------------------------------------- scanning helpers
def _text(src: str, tok: tuple[str, int, int]) -> str:
    return src[tok[1]:tok[2]]


def _partners(src: str, toks: list) -> dict[int, int] | None:
    """Matching bracket index for every bracket token (both directions); None when the brackets do not balance."""
    stack: list[int] = []
    match: dict[int, int] = {}
    for k, tok in enumerate(toks):
        if tok[0] != "p":
            continue
        t = _text(src, tok)
        if t in _OPEN:
            stack.append(k)
        elif t in _CLOSE:
            if not stack or _OPEN[_text(src, toks[stack[-1]])] != t:
                return None
            o = stack.pop()
            match[o], match[k] = k, o
    return match if not stack else None


def _enclosing(src: str, toks: list, k: int, match: dict[int, int]) -> int | None:
    """Index of the bracket that encloses token k, or None at the top level."""
    j = k - 1
    while j >= 0:
        t = _text(src, toks[j])
        if toks[j][0] == "p" and t in _CLOSE:
            j = match[j] - 1
            continue
        if toks[j][0] == "p" and t in _OPEN:
            return j
        j -= 1
    return None


# ---------------------------------------------------------------- 1. marker lines
def _strip_markers(src: str) -> str:
    lines = list(_MARKER_LINE.finditer(src))
    if not lines:
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    starts = {}
    for k, tok in enumerate(toks):
        starts[tok[1]] = k
    drop = []
    for m in lines:
        a, b = m.start(), m.end()
        body_start = a + len(m.group(0)) - len(m.group(0).lstrip(" \t"))
        k = starts.get(body_start)
        if k is None:  # inside a string, template literal, comment or regular expression
            continue
        covered = body_start
        while k < len(toks) and toks[k][1] < b:
            if toks[k][0] not in ("p", "word") or toks[k][1] != covered:
                break
            covered = toks[k][2]
            while covered < b and src[covered] in " \t\r":
                covered += 1
            k += 1
        if covered >= b:
            drop.append((a, b + 1 if b < len(src) and src[b] == "\n" else b))
    if not drop:
        return src
    out, last = [], 0
    for a, b in drop:
        out += [src[last:a]]
        last = b
    stripped = "".join(out) + src[last:]
    toks = _tokens(stripped)
    return stripped if toks is not None and _partners(stripped, toks) is not None else src


# ---------------------------------------------------------------- 2. forbidden names the module declares
def _rename_forbidden(src: str) -> str:
    names = sorted({m.group(0) for m in _FORBIDDEN_WORD.finditer(src)})
    if not names:
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    match = _partners(src, toks)
    if match is None:
        return src
    words = {_text(src, t) for t in toks if t[0] == "word"}
    has_class = "class" in words
    edits: list[tuple[int, int, str]] = []
    for name in names:
        spots = [k for k, t in enumerate(toks) if t[0] == "word" and _text(src, t) == name]
        renamed, declared, ambiguous = [], False, False
        for k in spots:
            prev = _text(src, toks[k - 1]) if k else ""
            nxt = _text(src, toks[k + 1]) if k + 1 < len(toks) else ""
            encl = _enclosing(src, toks, k, match)
            in_braces = encl is not None and _text(src, toks[encl]) == "{"
            if prev in (".", "?."):
                continue  # a property name
            if nxt == ":" and prev in ("{", ",") and in_braces:
                continue  # an object key (or a destructured key followed by its new name)
            prev2 = _text(src, toks[k - 2]) if k > 1 else ""
            if (prev in ("{", ",") and nxt in (",", "}") and in_braces) \
                    or (nxt == "(" and (prev in ("get", "set", "static", "async") or (prev == "*" and prev2 in ("{", "}", ";", ",")))) \
                    or (has_class and prev in ("{", "}", ";") and nxt == "("):
                ambiguous = True
                break
            renamed.append(k)
            declared = declared or _binds(src, toks, k, match, encl)
        if ambiguous or not declared or not renamed:
            continue
        new = name + "_"
        n = 2
        while new in words:
            new, n = f"{name}_{n}", n + 1
        words.add(new)
        edits += [(toks[k][1], toks[k][2], new) for k in renamed]
    if not edits:
        return src
    out, last = [], 0
    for a, b, new in sorted(edits):
        out += [src[last:a], new]
        last = b
    return "".join(out) + src[last:]


def _binds(src: str, toks: list, k: int, match: dict[int, int], encl: int | None) -> bool:
    """Whether the name token k declares a binding: after const/let/var/function/class, an arrow parameter, a parameter of
    a function or catch clause, or a later name in a const/let/var list."""
    prev = _text(src, toks[k - 1]) if k else ""
    nxt = _text(src, toks[k + 1]) if k + 1 < len(toks) else ""
    if prev in _DECLARE or nxt == "=>":
        return True
    if encl is not None and _text(src, toks[encl]) == "(":
        close = match[encl]
        after = _text(src, toks[close + 1]) if close + 1 < len(toks) else ""
        before = _text(src, toks[encl - 1]) if encl else ""
        before2 = _text(src, toks[encl - 2]) if encl > 1 else ""
        if after == "=>" or before in ("function", "catch") or (toks[encl - 1][0] == "word" and before2 == "function"):
            return True
    if prev == ",":  # const a = 1, window = 2: back to the statement start at this depth
        j = k - 1
        while j >= 0:
            t = _text(src, toks[j])
            if toks[j][0] == "p" and t in _CLOSE:
                j = match[j] - 1
                continue
            if toks[j][0] == "p" and (t in _OPEN or t == ";"):
                break
            if toks[j][0] == "word" and t in ("const", "let", "var"):
                return True
            j -= 1
    return False


# ---------------------------------------------------------------- 3. guards on members THREE does not offer
def _false_guards(src: str) -> str:
    members = {m.group(1) for m in _THREE_MEMBER.finditer(src)} - THREE_ALLOWED
    if not members:
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    match = _partners(src, toks)
    if match is None:
        return src
    by_member: dict[str, list[int]] = {}
    for k in range(len(toks) - 2):
        if toks[k][0] == "word" and _text(src, toks[k]) == "THREE" and _text(src, toks[k + 1]) == "." \
                and toks[k + 2][0] == "word" and _text(src, toks[k + 2]) in members:
            if k and _text(src, toks[k - 1]) in (".", "?."):
                continue
            by_member.setdefault(_text(src, toks[k + 2]), []).append(k)
    edits = []
    for spots in by_member.values():
        if spots and all(_is_guard(src, toks, k, match) for k in spots):
            edits += [(toks[k][1], toks[k + 2][2]) for k in spots]
    if not edits:
        return src
    out, last = [], 0
    for a, b in sorted(edits):
        out += [src[last:a], "false"]
        last = b
    return "".join(out) + src[last:]


def _is_guard(src: str, toks: list, k: int, match: dict[int, int]) -> bool:
    """Whether THREE.X at tokens k..k+2 is only checked for truth."""
    prev = _text(src, toks[k - 1]) if k else ";"
    nxt = _text(src, toks[k + 3]) if k + 3 < len(toks) else ";"
    if nxt in (".", "?.", "(", "[", "?.(", "?.[", "++", "--", "`") or nxt in _ASSIGN or toks[k + 3:k + 4] and toks[k + 3][0] in ("tmpl", "tmplh"):
        return False
    if prev == "!":
        return True  # !THREE.X: a boolean either way
    if nxt == "?" and prev in ("(", "=", "return", ",", ":", "?", "[", "{", ";", "}", "=>", "&&", "||"):
        return True  # the test of ?:
    if prev in (";", "{", "}") and nxt in ("&&", "||"):
        return True  # THREE.X && ...; as a statement: its value is dropped
    if prev not in ("(", "&&", "||") or nxt not in (")", "&&", "||"):
        return False
    encl = _enclosing(src, toks, k, match)
    if encl is None or _text(src, toks[encl]) != "(" or not encl or _text(src, toks[encl - 1]) not in ("if", "while"):
        return False
    j = encl + 1  # the condition, at its own depth: no assignment, ?? or comma that could pass the value on
    while j < match[encl]:
        t = _text(src, toks[j])
        if toks[j][0] == "p" and t in _OPEN:
            j = match[j] + 1
            continue
        if toks[j][0] == "p" and (t in _ASSIGN or t in ("??", ",")):
            return False
        j += 1
    return True


# ---------------------------------------------------------------- 4. garbled number and name tokens
def _fix_tokens(src: str) -> str:
    """Rule 4. Every place it edits is a syntax error as written: a number holding a non-ASCII digit; a number ending in
    `.`, or a `.` after which an expression starts, followed on the same line by a number word; two plain names one space
    apart; a hex number and one more hex run one space apart. A module without such a place comes back unchanged (and a
    module that fails the cheap text checks below is not scanned)."""
    if not _maybe_garbled(src):
        return src
    src = _ascii_digits(src)
    toks = _tokens(src)
    if toks is None:
        return src
    words = [_text(src, tok) for tok in toks]
    used: dict[str, int] = {}
    for tok, word in zip(toks, words):
        if tok[0] == "word":
            used[word] = used.get(word, 0) + 1
    edits: list[tuple[int, int, str]] = []
    for k, (kind, a, b) in enumerate(toks):
        word = words[k]
        digits = (NUMBER_WORDS.get(word) or _roman(word)) if kind == "word" else None
        if digits is not None and k and src[toks[k - 1][2]:a].strip(" \t") == "":
            pk, pa, pb = toks[k - 1]
            if pk == "num" and words[k - 1].endswith(".") and words[k - 1][:2].lower() not in ("0x", "0o", "0b"):
                edits.append((pb, b, digits))  # `0. eighty` -> `0.80`, `0. XVI` -> `0.16`
                continue
            if pk == "p" and words[k - 1] == "." and k > 1 and words[k - 2] in _EXPRESSION_BEFORE \
                    and toks[k - 2][0] in ("p", "word") \
                    and not (toks[k - 2][0] == "word" and k > 2 and words[k - 3] in (".", "?.")):  # `m.delete.first`: a property
                edits.append((pb, b, digits))  # `, . forty` -> `, .40`, `-. XVII` -> `-.17`
                continue
        if kind == "num" and word[:2] in ("0x", "0X") and k + 1 < len(toks) and toks[k + 1][0] in ("word", "num"):
            na, nb = toks[k + 1][1], toks[k + 1][2]
            if src[b:na] == " " and _HEX_TAIL.fullmatch(words[k + 1]) and len(word) - 2 + len(words[k + 1]) == 6:
                edits.append((a, nb, word + words[k + 1]))  # `0xeee ee9` -> `0xeeeee9`
                continue
        if kind == "word" and k + 1 < len(toks) and toks[k + 1][0] == "word":
            na, nb = toks[k + 1][1], toks[k + 1][2]
            joined = word + words[k + 1]
            if (src[b:na] == " " and word not in _NOT_PLAIN and words[k + 1] not in _NOT_PLAIN
                    and (k == 0 or words[k - 1] not in _NOT_PLAIN and words[k - 1] not in (".", "?."))
                    and used.get(joined, 0) >= 1):
                edits.append((a, nb, joined))  # `opt icDark` -> `opticDark`, a name the module uses elsewhere
    if not edits:
        return src
    out, last = [], 0
    for a, b, new in sorted(edits):
        if a < last:
            continue
        out += [src[last:a], new]
        last = b
    fixed = "".join(out) + src[last:]
    return fixed if _tokens(fixed) is not None else src


def _maybe_garbled(src: str) -> bool:
    """Whether the text holds a place rule 4 could edit: a non-ASCII decimal digit, a `.` then a number word, a hex number
    then one space and a hex run, or two names one space apart whose join is a name in the text."""
    if _DOT_NUMBER_WORD.search(src) or _DOT_ROMAN.search(src) or _HEX_SPLIT.search(src) or (
            not src.isascii() and _NON_ASCII_DIGIT.search(src)):
        return True
    names = None
    for m in _NAME_PAIR.finditer(src):
        if names is None:
            names = set(_WORD.findall(src))
        if m.group(1) + m.group(2) in names:
            return True
    return False


def _ascii_digits(src: str) -> str:
    """Non-ASCII decimal digits inside number tokens (`.২৬`, `-0.۳۰5`, `1.１７５`) as ASCII digits."""
    if src.isascii():
        return src
    toks = _tokens(src)
    if toks is None:
        return src
    edits = []
    for kind, a, b in toks:
        if kind != "num" or src[a:b].isascii():
            continue
        text = "".join(str(unicodedata.decimal(ch)) if not ch.isascii() and unicodedata.category(ch) == "Nd" else ch
                       for ch in src[a:b])
        if text != src[a:b]:
            edits.append((a, b, text))
    if not edits:
        return src
    out, last = [], 0
    for a, b, text in edits:
        out += [src[last:a], text]
        last = b
    fixed = "".join(out) + src[last:]
    return fixed if _tokens(fixed) is not None else src
