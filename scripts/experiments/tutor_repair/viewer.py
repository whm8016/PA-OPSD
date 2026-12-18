"""Build a static local viewer from signed predictions only. No remote requests."""

import sys
from .task import *


def card(x):
    cur, c, _ = split(x)

    def display(t):
        return dict(
            id=q(t),
            time=date(t).replace("T", " "),
            right=t.endswith("结果: 正确"),
            body=t.split("\n知识点:")[0].split("\n", 1)[1].replace("$$", ""),
        )

    return display(cur), [display(t) for t in c[H]]


def build(o, dest):
    d = rows(o / "panel02/dev.jsonl")
    models = rows(o / "scores01/cases.jsonl")
    scores = rows(o / "content01/paired.jsonl")
    refs = rows(o / "roles02/dev.jsonl")
    why = {k:{x["id"]:x for x in rows(o/f"content/{k}/evaluation/scores.jsonl")}
           for k in ("start","live","fixed")}
    assert len(scores) == len(models) == 140
    base = rows(o.parent / "harness_cross_20261216_r1/extra01/paired.jsonl")
    lookup = []
    for i, (a, m, b) in enumerate(zip(d, models, base, strict=True)):
        assert (
            all(r["id"] == a["A"]["id"] for r in m.values()) and a["A"]["id"] == b["id"]
        )
        cur, h = card(a["A"])
        uid=a["A"]["id"]
        assert scores[i]["id"] == uid == refs[i]["id"]
        for k, rec in why.items():
            assert all(scores[i][k][key]==score for key,score in rec[uid]["content_scores"].items())
        lookup.append(
            dict(
                i=i + 1,
                cur=cur,
                records={v: card(a[v])[1] for v in "ATB"},
                m={
                    k: {
                        v: dict(
                            text=case[v]["text"],
                            first=case[v]["first"],
                            hit=case[v]["hit"],
                            wrong=case[v]["wrong"],
                            safe=case[v]["safe"],
                        )
                        for v in "ATB"
                    }
                    for k, case in m.items()
                },
                refs=b["refs"],
                gold=refs[i]["text"],
                why={k:rec[uid]["reason"] for k,rec in why.items()},
                grade={k: scores[i][k] for k in ("start","live","fixed")},
                diag=b["old"],
                same=m["live"]["both"],
                before=m["start"]["both"],
            )
        )
    data = json.dumps(lookup, ensure_ascii=False).replace("<", "\\u003c")
    html = (
        Path(__file__)
        .with_name("view.html")
        .read_text("utf8")
        .replace("/*PAYLOAD*/", data)
    )
    with dest.open("x", encoding="utf8") as f:
        f.write(html)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
