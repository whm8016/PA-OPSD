from fractions import Fraction
import hashlib

OPS = "+-*/"


def stamp(s):
    return hashlib.sha256(s.encode()).hexdigest()[:18]


def calc(a, o, b):
    return {
        "+": Fraction(a + b),
        "-": Fraction(a - b),
        "*": Fraction(a * b),
        "/": Fraction(a, b),
    }[o]


def contrast(x, wrong):
    assert wrong in x["alts"]
    a, b = x["a"], x["b"]
    c, d = int(calc(a, x["op"], b)), int(calc(a, wrong, b))
    assert c != d
    return [
        dict(q=x["q"], goal=x["goal"], a=a, b=b, sym=op, rhs=v)
        for op, v in [(x["op"], c), (x["op"], d), (wrong, d), (wrong, c)]
    ]


def prompt(z, blind=False):
    e = f"{z['a']}{z['sym']}{z['b']}" + ("" if blind else "=" + str(z["rhs"]))
    return [
        dict(role="system", content="你是小学数学导师，先检查学生选择的数量关系。"),
        dict(
            role="user",
            content=f"题目：{z['q']}\n现在只讨论这一步：{z['goal']}\n学生写下：{e}\n只判断学生选用的运算能否正确表示这一步的数量关系，不考虑等号右边是否算对。只回答“对”或“错”。",
        ),
    ]
