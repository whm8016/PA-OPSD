"""Conservative arithmetic audit for written integer-division claims.

The question must supply a quotient and either remainder data or a finite
range. Only explicit equalities are checked. Unknown divisors are symbolic.
The parser never executes text from a model.
"""

import ast
import operator
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Affine:
    slope: Fraction
    const: Fraction

    @classmethod
    def number(cls, x):
        return cls(Fraction(0), Fraction(x))

    def __add__(self, b):
        return Affine(self.slope + b.slope, self.const + b.const)

    def __sub__(self, b):
        return Affine(self.slope - b.slope, self.const - b.const)

    def __mul__(self, b):
        if self.slope and b.slope:
            raise ValueError("nonlinear")
        return Affine(self.slope * b.const + b.slope * self.const, self.const * b.const)

    def __truediv__(self, b):
        if b.slope or not b.const:
            raise ValueError("variable or zero denominator")
        return Affine(self.slope / b.const, self.const / b.const)

    def impossible(self, r):
        if self.slope == 0:
            return self.const != 0
        root = -self.const / self.slope
        return root.denominator != 1 or root <= r

    def describe(self):
        return f"({self.slope})d+({self.const})"


def schema(head):
    text = unicodedata.normalize(
        "NFKC", head.split("\n知识点: ")[0].split("\nA: ")[0]
    ).replace("$", "")
    text = re.sub(r"\s+", "", text)

    def get(pattern):
        m = re.search(pattern, text)
        return int(m[1]) if m else None

    q = get(r"商(?:是|为)?(\d+)")
    if q is None:
        return None
    r = get(r"余(?:数)?(?:是|为)?(\d+)")
    if "没有余数" in text:
        r = 0
    d = get(r"(?:(?<!被)除数(?:是|为)|除以)(\d+)")
    both = get(r"和(?:是|为|等于)(\d+)")
    if both is not None and r is None:
        return None
    if both is not None:
        total = both - (q + r if "四数" in text else 0)
        d, remainder = divmod(total - r, q + 1)
        if remainder:
            return None
    if r is None and d is not None and "有余数" in text and "最大" in text:
        r = d - 1
    if r is None or r < 0 or q <= 0 or (d is not None and d <= r):
        return None
    if d is None and "被除数最小" in text:
        d = r + 1
    return dict(q=q, r=r, d=d, scale=get(r"同时扩大(\d+)倍") or 1)


def values(info):
    q, r = info["q"], info["r"]
    d = Affine.number(info["d"]) if info["d"] is not None else Affine(1, 0)
    return dict(
        A=d * Affine.number(q) + Affine.number(r),
        B=d,
        Q=Affine.number(q),
        R=Affine.number(r),
    )


WORDS = {"被除数": "A", "除数": "B", "商": "Q", "余数": "R"}
TOKEN = r"(?:被除数|除数|商|余数|\d|[+\-×÷*/()])"
EQUATION = re.compile(r"(" + TOKEN + r"+)=(" + TOKEN + r"+)")


def solve(text, env):
    if not 0 < len(text) <= 100:
        raise ValueError("size")
    for word, token in WORDS.items():
        text = text.replace(word, token)
    text = text.replace("×", "*").replace("÷", "/")
    if not re.fullmatch(r"[0-9ABQR+*/\-()]+", text) or "**" in text:
        raise ValueError("grammar")

    def visit(x):
        if (
            isinstance(x, ast.Constant)
            and type(x.value) is int
            and 0 <= x.value <= 100000
        ):
            return Affine.number(x.value)
        if isinstance(x, ast.Name) and x.id in env:
            return env[x.id]
        if isinstance(x, ast.BinOp):
            op = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
            }.get(type(x.op))
            if op:
                return op(visit(x.left), visit(x.right))
        raise ValueError("unsupported")

    return visit(ast.parse(text, mode="eval").body)


def evaluate(text, info):
    if not info:
        return []
    env = values(info)
    records = []

    def add(clause, a, b, reason):
        diff = a - b
        # This is never a claim of full correctness. If any legal divisor can
        # satisfy the equality then the conservative check abstains.
        records.append(
            dict(
                clause=clause,
                kind=reason,
                left=a.describe(),
                right=b.describe(),
                reject=diff.impossible(info["r"]),
            )
        )

    for ln in text.splitlines():
        line = unicodedata.normalize("NFKC", ln)
        line = re.sub(r"\s+", "", line).replace("(总和)", "")
        # Keep the measure word bound to the quantity. Cutting off the left part
        # of "5个除数+1个除数=60" would falsely accuse "除数=60".
        line = re.sub(r"(\d+)个(被除数|除数|余数)", r"\1×\2", line)
        line = re.sub(r"^\d+\.(?=[被除余商])", "", line)
        for m in EQUATION.finditer(line):
            if re.search(r"[=÷×+个倍\-.a-zA-Z]$", line[: m.start()]) or re.match(
                r"[=?个倍.a-zA-Z]", line[m.end() :]
            ):
                continue
            try:
                left, right = (solve(v, env) for v in m.groups())
            except (SyntaxError, ValueError):
                continue
            add(m[0], left, right, "equation")
        if info["scale"] > 1:
            # The numeral may be the value of correct arithmetic and nonetheless
            # fill the wrong role. Require an explicit assertion, not a question.
            for m in re.finditer(
                r"(?:新的|现在的|扩大后的)商(?:应该|应)?(?:为|是):?(?:[0-9×+()\-]+=)?([0-9]+)(?=[。!，,；;]|$)",
                line,
            ):
                add(m[0], Affine.number(int(m[1])), env["Q"], "scaled_quotient")
            for m in re.finditer(r"(?:符合|结果是)[“‘]?商(\d+)余(\d+)", line):
                add(m[0], Affine.number(int(m[1])), env["Q"], "scaled_quotient")
                add(
                    m[0],
                    Affine.number(int(m[2])),
                    env["R"] * Affine.number(info["scale"]),
                    "scaled_remainder",
                )
        for m in re.finditer(
            r"被除数比除数(?:多出?|大了?)(?:多少\?\(即[“‘]?余数)?(\d+)", line
        ):
            if line[m.end() : m.end() + 1] in ("?", "倍"):
                continue
            add(m[0], env["A"] - env["B"], Affine.number(int(m[1])), "difference")
    return records
