"""Check visible history and earlier/equal-time raw attempts. Diagnostics never enter scores."""

import re
import statistics
import sys

from ..dk_teacher128.evidence import date, evidence, labels, raw, result
from . import OLD, R, dump, header, lines, load, qid, read, rows, sha


def archive(dev):
    assert (
        sha(raw / "manifest.json")
        == "4b7b40c22d66b22872e5d9be1bf168c4329cf480b29eb4c10f338b96d6178598"
    )
    fn = "dev_prompts.jsonl" if dev else "sft_legacy.jsonl"
    assert sha(raw / fn) == read(raw / "manifest.json")["files"][fn]
    refs = {x["sample_id"]: x["messages"][1]["content"] for x in rows(raw / fn)}
    assert len(refs) == (140 if dev else 420)
    xs = load()[int(dev)]
    data = []
    for x in xs:
        base = refs[x["id"]]
        ev = evidence(x, base)
        assert ev["later"] == 0
        now = date(header(x))
        h = base.split("### CURRENT QUESTION")[0]
        ties = {
            b.splitlines()[0].strip("[]")
            for b in re.split(r"(?m)(?=^\[\d+\]\s*$)", h)[1:]
            if date(b) == now
        }
        ev["ties"] = ties
        data.append((x, ev))
    return data


def examine(x, ev, s):
    info = labels(x, ev, s)
    missing = set(info["absent"])
    info["never"] = sorted(missing - ev["ties"])
    info["tied"] = sorted(missing & ev["ties"])
    info["chars"] = len(s)
    info["generic_cue"] = bool(re.search(r"以前|刚才|之前|曾经|上次|过的|还记得", s))
    first = re.split("[。！!？?]", s, maxsplit=1)[0]
    info["praise_candidates"] = [
        k
        for k in info["wrong_only"]
        if ("[" + k + "]" in first or "【" + k + "】" in first)
        and re.search(
            r"做对|答对|算对|非常棒|很棒|做得好|掌握|准确|正确|成功|顺利|出色|很好|轻松|没问题",
            first,
        )
    ]
    info["praise_text"] = first if info["praise_candidates"] else ""
    return info


def counts(data):
    ks = [
        "n",
        "visible",
        "outside",
        "recoverable",
        "absent",
        "never",
        "tied",
        "wrong_only",
        "generic_cue",
        "praise_candidates",
    ]
    return dict(
        {k: sum(bool(v[k]) for v in data) for k in ks},
        people=len(data),
        chars=statistics.mean(v["chars"] for v in data),
    )


def train():
    out = R / "train_history01"
    out.mkdir()
    b = rows(R / "b.jsonl")
    sources = rows(R / "sources.jsonl")
    targets = rows(OLD / "joint01/result/rollouts.jsonl")
    dk = rows(OLD / "demo01/result/rollouts.jsonl")
    items = []
    for (x, ev), y, z, orig, alt in zip(
        archive(False), b, sources, targets, dk, strict=True
    ):
        assert x["id"] == y["id"] == z["id"] == orig["id"] == alt["id"]
        v = dict(
            i=len(items) + 1,
            id=x["id"],
            q=qid(x),
            changed=z["used"],
            a=examine(x, ev, x["content"]),
            b=examine(x, ev, y["content"]),
            visible=len(ev["visible"]),
            correct_visible=sum(result(u) == "正确" for u in ev["visible"]),
        )
        v["a"]["target"] = len(orig["gold"])
        v["b"]["target"] = len(alt["tokens"])
        assert (orig["gold"] != alt["tokens"]) == z["used"]
        items.append(v)
    stats = {}
    for group, subset in [
        ("all", items),
        ("changed", [x for x in items if x["changed"]]),
        ("fallback", [x for x in items if not x["changed"]]),
    ]:
        stats[group] = {
            k: dict(
                counts([x[k] for x in subset]),
                over192=sum(x[k]["target"] > 192 for x in subset),
                target=sum(x[k]["target"] for x in subset),
            )
            for k in ("a", "b")
        }
    lines(out / "history.jsonl", items)
    dump(out / "summary.json", stats)
    print(stats)


def development():
    from .analysis import ALL, tagged

    out = R / "dev_history01"
    out.mkdir()
    answers = tagged()
    items = []
    for i, (x, ev) in enumerate(archive(True)):
        entry = dict(
            i=i + 1,
            q=qid(x),
            id=x["id"],
            visible=len(ev["visible"]),
            correct_visible=sum(result(u) == "正确" for u in ev["visible"]),
        )
        for k, a in answers.items():
            assert a[i]["id"] == x["id"]
            entry[k] = examine(x, ev, a[i]["content"])
        items.append(entry)
    stats = {k: counts([x[k] for x in items]) for k in ALL}
    lines(out / "history.jsonl", items)
    dump(out / "summary.json", stats)
    print(stats)


if __name__ == "__main__":
    {"train": train, "dev": development}[sys.argv[1]]()
