"""Post-lock aggregation. Every assertion retains its blinded quote and evidence."""

from collections import Counter
from datetime import datetime
import shutil, sys
from .__main__ import ROOT, read, rows, sha, dump


def detail(source, out):
    v = read(source / "verified.json")
    assert all(sha(source / k) == h for k, h in v["files"].items())
    items = rows(source / "records.jsonl")
    labels = {}
    cards = {}
    for d, h in v["locks"].items():
        deck = ROOT / d
        assert sha(deck / "lock.json") == h
        verify = read(deck / "sublock.json")
        assert verify["types"] == sha(deck / "subtypes.json") and verify["lock"] == h
        types = read(deck / "subtypes.json")
        cat = list(types.values())
        marks = rows(deck / "marks.jsonl")
        for flag, block in (("G", cat[:4]), ("Q", cat[4:6]), ("R", cat[6:])):
            assert {t["key"] for t in marks if flag in t["flags"]} == set(
                sum(block, [])
            )
        for k, ids in types.items():
            labels.setdefault(k, set()).update(ids)
        cards = {x["pid"]: x for x in rows(deck / "cards.jsonl")}
    assert len(cards) == 24
    names = list(dict.fromkeys(x["arm"] for x in items))
    stats = {}
    paired = {}
    note = [
        "# 逐人历史陈述原文与依据",
        "",
        "同一采样序号下合并展示不同来源。只列被核查的历史陈述，全文、时间戳和原卡见原始记录。",
    ]
    index = {(x["arm"], x["pid"]): x for x in items}
    assert len(index) == 24 * len(names) == len(items)
    for a in names:
        group = [index[a, i] for i in cards]
        stats[a] = dict(
            **read(source / "counts.json")[a],
            **{z: sum(t["key"] in keys for t in group) for z, keys in labels.items()},
            hard=sum(
                t["key"] in list(labels.values())[4]
                or "R" in t["flags"]
                or "W" in t["flags"]
                for t in group
            ),
            prior_guess=sum(t["guessing"] and "M" not in t["flags"] for t in group),
            matched_guess=sum(
                t["guessing"] and "F" in t["flags"] and "M" not in t["flags"]
                for t in group
            ),
        )
        if a != "b0":
            paired[a + "-b0"] = {
                k: dict(
                    Counter(
                        str(int(index["b0", i][k])) + str(int(index[a, i][k]))
                        for i in cards
                    )
                )
                for k in ("problem", "guessing")
            }
    for i, c in cards.items():
        q = c["question"].splitlines()[1]
        note.extend(
            [
                "",
                f"## P{i:02}　当前题 {q}",
                "",
                f"可见 {len(c['visible'])} 条，严格早于当前 {len(c['prior'])} 条，排除同刻 {len(c['same'])} 条。",
                "",
            ]
        )
        for a in names:
            rec = index[a, i]
            for x in rec["evidence"]:
                note.append(
                    f"- {a} · {x['key']} · {x['flags']}　“{x['quote']}”　{x['reason']}"
                )
    out.mkdir(exist_ok=False)
    shutil.copyfile(__file__, out / "detail.py")
    dump(
        out / "summary.json",
        dict(
            stats=stats,
            paired=paired,
            n=len(items),
            people=24,
            past=sum(len(x["prior"]) for x in cards.values()),
            same=sum(len(x["same"]) for x in cards.values()),
            visible=sum(len(x["visible"]) for x in cards.values()),
        ),
    )
    (out / "逐条依据.md").write_text("\n".join(note) + "\n", "utf8")
    dump(
        out / "verified.json",
        dict(
            source=sha(source / "verified.json"),
            subtypes={d: sha(ROOT / d / "sublock.json") for d in v["locks"]},
            time=datetime.now().isoformat(),
            files={p.name: sha(p) for p in out.iterdir()},
        ),
    )


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 3
    detail(ROOT / sys.argv[1], ROOT / sys.argv[2])
