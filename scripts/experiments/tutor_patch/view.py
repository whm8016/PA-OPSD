"""Offline three-way comparison of real errors, editing and grade reasons."""

from pathlib import Path
import json, sys
from .prepare import H, rows, load, dump, digest, ARMS
from ..tutor_handoff.content import FIELDS, avg


def run(out):
    out.mkdir()
    root = out.parent
    drafts = {s["hash"]: s for s in rows(root / "grade01/audited.jsonl")}
    old = rows(H / "grade01/paired.jsonl")
    preds = {
        r["i"]: r["pred"]
        for r in rows(root / "stable01/1216/pred.jsonl")
        if r["arm"] == "joint42"
    }
    data = []
    for p in rows(root / "prep01/plan.jsonl"):
        i = p["i"]
        values = {}
        for m in ARMS:
            t = drafts[p["actions"][m]]
            parts = []
            start = 0
            src = drafts[p["actions"]["original"]]["content"]
            for op in p["spans"]:
                parts.extend([src[start : op["l"]], op[m]])
                start = op["r"]
            parts.append(src[start:])
            assert "".join(parts) == t["content"]
            values[m] = dict(
                parts=parts,
                scores=[t["score"][k] for k in FIELDS[:4]],
                avg=avg(t["score"]),
                reason=t["reason"],
                **p["stats"][m],
            )
        before = old[i - 1]["scores"]
        data.append(
            dict(
                i=i,
                q=p["q"],
                stem=p["stem"],
                note=p["note"],
                e=p["e"],
                extent=p["extent"],
                category=p["category"],
                arms=values,
                old=before["full"],
                cut=before["live3"],
                live=preds[i]["live3"]["pos"],
                fixed=preds[i]["fixed3"]["pos"],
            )
        )
    tpl = Path(__file__).with_name("reader.html")
    dst = out / "同题三稿.html"
    with dst.open("x", encoding="utf8") as w:
        w.write(
            tpl.read_text("utf8").replace(
                "/*DATA*/", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
            )
        )
    dump(
        out / "manifest.json",
        {
            str(f): digest(f)
            for f in (
                tpl,
                dst,
                Path(__file__),
                root / "grade01/audited.jsonl",
                root / "stable01/1216/pred.jsonl",
            )
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
