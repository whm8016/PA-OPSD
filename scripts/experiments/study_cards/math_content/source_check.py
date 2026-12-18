"""Read only the training question IDs from the source, reconstruct the exact CE and teacher text."""

import ast
import json
import operator
import re
import sys
from fractions import Fraction
from pathlib import Path

from ..grounded_opd.panel import make
from ..lesson_rank.pack import OLD, extract, load, read, sha, write

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calc(expr):
    def visit(node):
        if type(node) is ast.Constant and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        raise ValueError(expr)

    return visit(ast.parse(expr, mode="eval").body)


def equations(text):
    raw = (
        text.replace(r"\times", "*")
        .replace(r"\div", "/")
        .replace(r"\left", "")
        .replace(r"\right", "")
        .translate(str.maketrans("×÷＋－−＝（）", "*/+--=()"))
        .replace("$", "")
    )
    # Keep the whole numeric island. Discard symbolic expressions and partial equations.
    for m in re.finditer(r"[\d.()+*/= \t-]+", raw):
        if re.search(r"\d\s+\d", m.group()):
            continue
        s = re.sub(r"\s", "", m.group()).removesuffix(".")
        if s.startswith(("+", "-")) or re.match(
            r"^(?:余|…|\\(?:cdots|ldots)|\.{2,})", raw[m.end() :]
        ):
            continue
        if not (4 <= len(s) <= 96 and "=" in s and re.search(r"[-+*/]", s)):
            continue
        if re.search(
            r"[a-zA-Z_□?]",
            raw[max(0, m.start() - 1) : m.start()] + raw[m.end() : m.end() + 1],
        ):
            continue
        try:
            parts = [calc(v) for v in s.split("=")]
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        yield {
            "expr": s,
            "equal": len(set(parts)) == 1,
            "values": [str(v) for v in parts],
        }


def run(out):
    assert __debug__
    out.mkdir()
    src = OLD / "panel01"
    path = src / "train.jsonl"
    assert sha(path) == load(OLD / "bundle.json")["train"]
    gold, notes = [src / "inputs" / (x + ".jsonl") for x in ("sft420", "neutral420")]
    rows = read(path)
    assert len(rows) == 420 and len({r["id"] for r in rows}) == 420
    answers = []
    for i, (r, g, n) in enumerate(zip(rows, read(gold), read(notes), strict=True), 1):
        # Match the training pack's JSON representation of tuples in sentence spans.
        assert json.loads(json.dumps(make(g, n))) == r
        q = extract(r["public"])[0]
        public = r["public"][1]["content"]
        message = r["teacher"][1]["content"]
        assert message.startswith(public)
        priv = message[len(public) :]
        answers.append(
            {
                "i": i,
                "qid": q,
                "demo": r["content"],
                "teacher": priv,
                "ce_checks": list(equations(r["content"])),
                "teacher_checks": list(equations(priv)),
            }
        )
    keys = sorted({r["qid"] for r in answers}, key=int)
    assert len(keys) == 112
    source = Path("data/xes3g5m/official/XES3G5M/metadata/questions.json")
    metadata = load(source)
    questions = []
    for q in keys:
        raw = metadata[q]
        items = [v for v in answers if v["qid"] == q]
        for v in items:
            assert (
                raw["content"].strip()
                in rows[v["i"] - 1]["public"][1]["content"].split("学情记录\n")[0]
            )
        questions.append(
            {
                "qid": q,
                "indices": [v["i"] for v in items],
                "content": raw["content"],
                "analysis": raw["analysis"],
                "answer": raw["answer"],
                "options": raw["options"],
                "copied_in_demo": [
                    v["i"]
                    for v in items
                    if raw["analysis"] and raw["analysis"] in v["demo"]
                ],
                "copied_in_teacher": [
                    v["i"]
                    for v in items
                    if raw["analysis"] and raw["analysis"] in v["teacher"]
                ],
                "checks": list(equations(raw["analysis"])),
            }
        )
    write(out / "questions.jsonl", questions)
    write(out / "train.jsonl", answers)
    summary = {
        "inputs": {str(p): sha(p) for p in (path, gold, notes, source, Path(__file__))},
        "cases": len(answers),
        "questions": len(questions),
    }
    for data, k in [
        (answers, "ce_checks"),
        (answers, "teacher_checks"),
        (questions, "checks"),
    ]:
        z = [(v["qid"], v.get("i"), x) for v in data for x in v[k]]
        summary[k] = {
            "equations": len(z),
            "rows": sum(bool(v[k]) for v in data),
            "flags": [x for x in z if not x[2]["equal"]],
        }
        print(k, summary[k])
    for k in ("copied_in_demo", "copied_in_teacher"):
        summary[k] = sum(len(r[k]) for r in questions)
    for q, needle in [("1094", "10个玻璃球"), ("2807", "51.8"), ("2524", "÷22")]:
        hits = [r for r in answers if r["qid"] == q]

        def norm(s):
            return re.sub(r"[\s$]", "", s).replace(r"\div", "÷")

        assert needle in norm(metadata[q]["analysis"])
        summary[q] = {
            "indices": [r["i"] for r in hits],
            "matches": [
                r["i"]
                for r in hits
                if any(needle in norm(r[k]) for k in ["teacher", "demo"])
            ],
        }
    print(
        {
            k: summary[k]
            for k in ["1094", "2807", "2524", "copied_in_demo", "copied_in_teacher"]
        }
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), "utf8"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
