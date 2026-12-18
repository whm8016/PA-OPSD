"""Standalone offline viewer, six conditions, original outputs and score reasons."""

import json
import sys
from pathlib import Path

from .cross_queue import load, read


def render(root, dest):
    rows = read(root / "extra01/paired.jsonl")
    paired = read(root / "stats01/paired.jsonl")
    old = root.parent / "grounded_opd_bupt_20261215_r1/uniform/evaluation/scores.jsonl"
    reasons = {(x["id"], "A"): x["reason"] for x in read(old) if x["arm"] == "uniform"}
    reasons.update(
        {
            (x["id"], x["arm"]): x["reason"]
            for x in read(root / "evaluation/scores.jsonl")
        }
    )
    assert len(rows) == 140
    for x, r in zip(rows, paired, strict=True):
        assert x["id"] == r["id"]
        for a in "ABCD":
            x[a]["scores"] = r["scores"][a]
            x[a]["reason"] = reasons.get((x["id"], r["source"][a]))
            assert bool(x[a]["reason"]) == bool(x[a]["scores"])
        del x["id"]
    summary = load(root / "stats01/summary.json")
    html = Path(__file__).with_suffix(".html").read_text("utf8")
    rendered = html.replace(
        "/*PAYLOAD*/",
        json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False).replace(
            "<", r"\u003c"
        ),
    )
    assert not dest.exists()
    dest.write_text(rendered, "utf8")
    print(dest.stat().st_size)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
