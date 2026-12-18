"""Local reader. No network, student identifiers or gold answers."""

from pathlib import Path
import sys, json
from .pack import rows, dump, digest
from .prepare import METHODS, DIMS
from .content import avg


def run(out, src):
    out.mkdir()
    root = out.parent
    panel = rows(root / "verify02/cases.jsonl")
    plain = {x["i"]: x for x in rows(src / "paired.jsonl")}
    texts = {x["hash"]: x for x in rows(src / "audited.jsonl")}
    subset = []
    for r in panel:
        grade = {}
        for m in METHODS:
            k = r["scores"][m]
            if r["arm"] == "joint42":
                t = texts[plain[r["i"]]["actions"][m]]
                assert r["t"][: r["ends"][k["b"] - 1]] == t["content"]
                s = t["score"]
                grade[m] = dict(
                    avg=avg(s),
                    vals=[s[d] for d in DIMS] if s else [],
                    reason=t["reason"],
                    origin=t["origin"],
                )
        rec = {
            k: r[k] for k in ("arm", "i", "q", "stem", "t", "ends", "a", "p", "e", "d")
        }
        subset.append(
            dict(**rec, grade=grade, flags={m: r["scores"][m] for m in METHODS})
        )
    assert len(subset) == 172
    tpl = Path(__file__).with_name("reader.html")
    fname = out / "逐句对照.html"
    with fname.open("x", encoding="utf8") as fp:
        fp.write(
            tpl.read_text("utf8").replace(
                "/*DATA*/",
                json.dumps(subset, ensure_ascii=False).replace("<", "\\u003c"),
            )
        )
    dump(
        out / "receipt.json",
        {
            str(f): digest(f)
            for f in [
                Path(__file__),
                tpl,
                root / "verify02/cases.jsonl",
                src / "paired.jsonl",
                src / "audited.jsonl",
                fname,
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
