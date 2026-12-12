"""The model's own pitch of its whole object: an X rotation it writes on the object its function returns, read from the
module text only (the module is never run).

The whole object is the variable every return of the model's function returns, and, when that variable is a new Group or
Object3D declared once that gets exactly one child (one add, outside loops and nested functions, of one variable, with no
other write to its children), that child too. The X rotations read on them, in the function's own body (nested functions
are not read), are: rotation.x = / += / -=, rotation.set(x, ...), rotateX(a), rotation.copy / setRotationFromEuler /
quaternion.setFromEuler of a new Euler(x, ...), applyMatrix4 / setRotationFromMatrix / quaternion.setFromRotationMatrix of a
makeRotationX(a) matrix (inline or a variable assigned once), and rotateOnAxis / setRotationFromAxisAngle /
quaternion.setFromAxisAngle about the axis (+-1, 0, 0). Angles are read when they are constant arithmetic (numbers, Math
constants and calls, degToRad, module constants). The pitch is the sum over the object and its child of each one's net
rotation in text order, in degrees in (-180, 180]; positive turns the top toward the front camera (+Z), the way the
photo-elevation pitch of tilt.py turns it. A rotation that cannot be read (a value that is not constant, a statement under
a condition or in a loop, another operator) makes the pitch unknown."""
from __future__ import annotations

import math
import re
from functools import lru_cache

from .stretch import _ASSIGN, _NAME, _Module

MIN_DEGREES = 5.0  # smaller net rotations are not a pitch
_GROUP = re.compile(r"\s*new\s+(?:THREE\s*\.\s*)?(?:Group|Object3D)\s*\(\s*\)")
_EULER = re.compile(r"\s*new\s+(?:THREE\s*\.\s*)?Euler\s*\(")
_AXIS = re.compile(r"\s*new\s+(?:THREE\s*\.\s*)?Vector3\s*\(")
_ROTATION_X = re.compile(r"\s*makeRotationX\s*\(")
_CONDITION = re.compile(r"\b(?:if|for|while|switch|catch|with)\s*$|\b(?:else|do|try|finally)\s*$")


@lru_cache(maxsize=256)
def pitch(raw: str) -> tuple[str, float | None]:
    """("none", 0.0), ("forward", degrees), ("back", degrees) or ("unknown", None) for the module text `raw` (the model's
    module or a wrapped one). Never raises: a text that cannot be read gives ("none", 0.0)."""
    if not raw:
        return "none", 0.0
    try:
        return _Reader(raw).pitch()
    except Exception:  # noqa: BLE001  a reader that cannot read the text takes no decision
        return "none", 0.0


def keeps_own_pitch(raw: str) -> bool:
    """Whether a module is treated as already pitched by its model: a forward pitch of MIN_DEGREES or more, or an X rotation
    of the whole object that cannot be read."""
    state, _ = pitch(raw)
    return state in ("forward", "unknown")


class _Reader(_Module):
    def pitch(self) -> tuple[str, float | None]:
        main = self.main()
        if main is None:
            return "none", 0.0
        names = {self.code[a:b].strip() for a, b in self.returns(main)}
        if len(names) != 1 or not re.fullmatch(_NAME, next(iter(names))):
            return "none", 0.0
        top = names.pop()
        targets = [top]
        child = self.single_child(main, top)
        if child is not None:
            targets.append(child)
        total, unknown, found = 0.0, False, False
        for name in targets:
            steps = self.rotations(main, name)
            if not steps:
                continue
            found = True
            net = 0.0
            for op, value, conditional in steps:
                if value is None or conditional or op not in ("=", "+=", "-="):
                    unknown = True
                    continue
                net = value if op == "=" else net + value if op == "+=" else net - value
            total += net
        if not found:
            return "none", 0.0
        if unknown:
            return "unknown", None
        degrees = (total + 180.0) % 360.0 - 180.0
        degrees = 180.0 if degrees == -180.0 else round(degrees, 6)
        if abs(degrees) < MIN_DEGREES:
            return "none", degrees
        return ("forward" if degrees > 0 else "back"), degrees

    def own(self, main, k: int) -> bool:
        return self.innermost(k) is main

    def constant(self, name: str, depth: int) -> float | None:
        """A module constant as stretch reads it, or one declared in a list (`const A = 1, B = A / 2;`): written once, in
        a const / let / var statement, no parameter of that name, constant initialiser."""
        value = super().constant(name, depth)
        if value is not None or depth >= 3 or name in self.param_names:
            return value
        written = list(re.finditer(r"(?<![\w$.])" + re.escape(name) + r"\s*(?:[-+*/%]?=(?![=>])|\+\+|--)", self.code))
        if len(written) != 1 or not re.fullmatch(r"\s*=", self.code[written[0].start() + len(name):written[0].end()]):
            return None
        statement = max(self.code.rfind(";", 0, written[0].start()), self.code.rfind("{", 0, written[0].start()),
                        self.code.rfind("}", 0, written[0].start()))
        head = self.code[statement + 1:written[0].start()]
        if not re.match(r"\s*(?:const|let|var)\b", head) or not self.at_top(statement + 1, written[0].start()):
            return None
        start = written[0].end()
        return self.number(self.text[start:self.expression_end(start)], depth + 1)

    def single_child(self, main, name: str) -> str | None:
        decls = [m for m in re.finditer(r"\b(?:const|let|var)\s+" + re.escape(name) + r"\s*=(?![=>])", self.code[main.start:main.end])]
        if len(decls) != 1:
            return None
        at = main.start + decls[0].end()
        if not _GROUP.match(self.code, at):
            return None
        adds = [m for m in re.finditer(r"(?<![\w$.])" + re.escape(name) + r"\s*\.\s*add\s*\(", self.code[main.start:main.end])]
        if len(adds) != 1 or re.search(r"(?<![\w$.])" + re.escape(name) + r"\s*\.\s*(?:attach\s*\(|children\s*(?:=(?![=>])|"
                                       r"\.\s*(?:push|unshift|splice)\s*\())", self.code[main.start:main.end]):
            return None
        k = main.start + adds[0].start()
        opened = main.start + adds[0].end() - 1
        if not self.own(main, k) or self.in_loop(main, k):
            return None
        args = self.args(opened)
        if not args or len(args) != 1:
            return None
        arg = self.code[args[0][0]:args[0][1]].strip()
        return arg if re.fullmatch(_NAME, arg) and arg != name else None

    def conditional(self, main, k: int) -> bool:
        """Whether k lies under a condition or in a loop of the function's body (an if / else / loop / switch block, or a
        ?: / && / || / ?? in its statement)."""
        if self.in_loop(main, k):
            return True
        j = k - 1
        while j > main.start:
            opened = self.opener(j)
            if opened is None or opened <= main.start:
                break
            head = self.code[max(main.start, opened - 40):opened]
            if self.code[opened] == "{":
                before = self.prev(opened - 1)
                if before >= 0 and self.code[before] == ")":
                    paren = self.pairs.get(before)
                    if paren is not None and _CONDITION.search(self.code[max(main.start, paren - 12):paren]):
                        return True
                elif _CONDITION.search(head):
                    return True
            elif self.code[opened] == "(" and _CONDITION.search(head):
                return True
            j = opened - 1
        line = self.code.rfind(";", main.start, k)
        line = max(line, self.code.rfind("{", main.start, k), self.code.rfind("}", main.start, k))
        statement = self.code[line + 1:k]
        return bool(re.search(r"\?|&&|\|\|", statement))

    def value(self, start: int, end: int) -> float | None:
        number = self.number(self.text[start:end])
        return None if number is None else math.degrees(number)

    def matrix_angle(self, main, start: int, end: int) -> float | None | bool:
        """The angle of a makeRotationX matrix written inline or held by a variable assigned once; False: not one."""
        text = self.code[start:end].strip()
        if re.fullmatch(_NAME, text):
            assigned = [m for m in re.finditer(r"(?<![\w$.])" + re.escape(text) + r"\s*=(?![=>])", self.code)]
            if len(assigned) != 1:
                return False
            start = assigned[0].end()
            end = self.expression_end(start)
        found = re.search(r"makeRotationX\s*\(", self.code[start:end])
        if not found:
            return False
        args = self.args(start + found.end() - 1)
        return self.value(*args[0]) if args else None

    def axis_sign(self, start: int, end: int) -> int:
        made = _AXIS.match(self.code, start)
        if not made:
            return 0
        args = self.args(made.end() - 1)
        if not args or len(args) != 3:
            return 0
        values = [self.number(self.text[a:b]) for a, b in args]
        if any(v is None for v in values) or values[1] != 0 or values[2] != 0 or abs(values[0]) != 1:
            return 0
        return int(values[0])

    def rotations(self, main, name: str) -> list[tuple[str, float | None, bool]]:
        """The X rotations on `name` in the function's own body, in text order: (operator, degrees or None, conditional)."""
        n = re.escape(name)
        found: list[tuple[int, str, float | None]] = []
        lo, hi = main.start, main.end
        for m in re.finditer(r"(?<![\w$.])" + n + r"\s*\.\s*rotation\s*\.\s*x" + _ASSIGN.pattern, self.code[lo:hi]):
            k = lo + m.start()
            if self.own(main, k):
                op = m.group(1)
                s = lo + m.end()
                found.append((k, op if op in ("=", "+=", "-=") else "other", self.value(s, self.expression_end(s))))
        calls = r"(?<![\w$.])" + n + r"\s*\.\s*(rotation\s*\.\s*set|rotateX|rotation\s*\.\s*copy|setRotationFromEuler|" \
            r"quaternion\s*\.\s*setFromEuler|applyMatrix4|setRotationFromMatrix|quaternion\s*\.\s*setFromRotationMatrix|" \
            r"rotateOnAxis|setRotationFromAxisAngle|quaternion\s*\.\s*setFromAxisAngle)\s*\("
        for m in re.finditer(calls, self.code[lo:hi]):
            k = lo + m.start()
            if not self.own(main, k):
                continue
            kind = re.sub(r"\s+", "", m.group(1))
            args = self.args(lo + m.end() - 1) or []
            if not args:
                continue
            a0 = args[0]
            if kind == "rotation.set":
                found.append((k, "=", self.value(*a0)))
            elif kind == "rotateX":
                found.append((k, "+=", self.value(*a0)))
            elif kind in ("rotation.copy", "setRotationFromEuler", "quaternion.setFromEuler"):
                made = _EULER.match(self.code, a0[0])
                if made:
                    inner = self.args(made.end() - 1) or []
                    found.append((k, "=", self.value(*inner[0]) if inner else None))
            elif kind in ("applyMatrix4", "setRotationFromMatrix", "quaternion.setFromRotationMatrix"):
                angle = self.matrix_angle(main, *a0)
                if angle is not False:
                    found.append((k, "+=" if kind == "applyMatrix4" else "=", angle))
            elif len(args) >= 2:
                sign = self.axis_sign(*a0)
                if sign:
                    angle = self.value(*args[1])
                    found.append((k, "+=" if kind == "rotateOnAxis" else "=", None if angle is None else sign * angle))
        found.sort(key=lambda item: item[0])
        return [(op, value, self.conditional(main, k)) for k, op, value in found]
