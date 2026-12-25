"""Local-only reading page, without account IDs, judge reasoning or external requests."""

import json
import sys

from . import R, card, header, load, read, rows, sha
from .analysis import ALL, KEYS


def page(folder):
    _, dev = load()
    root = R / folder
    stats = read(root / "paired.json")
    assert sha(root / "responses.jsonl") == stats["files"]["responses"]
    assert (
        sha(R / "blind01/judgments.jsonl") == read(R / "blind01/counts.json")["labels"]
    )
    votes = {z["i"]: z for z in rows(R / "blind01/judgments.jsonl")}
    assert sha(R / "past01/judgments.jsonl") == read(R / "past01/counts.json")["sha"]
    past = {z["i"]: z for z in rows(R / "past01/judgments.jsonl")}
    source = R / "state01"
    assert sha(source / "dev.jsonl") == read(source / "summary.json")["saved"]["dev"]
    states = {z["i"]: z for z in rows(source / "dev.jsonl")}
    assert len(states) == 140
    marks = read(R / "blind01/protocol.json")["labels"]
    records = []
    for v, x, h in zip(
        rows(root / "responses.jsonl"),
        dev,
        rows(R / "dev_history01/history.jsonl"),
        strict=True,
    ):
        assert v["id"] == x["id"] == h["id"] and v["i"] == h["i"]
        i = v["i"]
        assert past[i]["current"] == v["q"]
        s = states[i]
        assert s["q"] == v["q"] and s["visible"] == len(card(x)["可引用历史"])
        r = dict(
            i=i,
            q=v["q"],
            image=v["image"],
            task=header(x),
            old=card(x)["可引用历史"],
            state=s,
            prediction=v["prediction"],
            strategy=x["public"][1]["content"].split("教学策略：")[-1].splitlines()[0],
        )
        r["cases"] = []
        for k in ALL:
            m = v[k]
            mark = votes[i][k] if i in votes else {}
            signals = []
            for key, title in [
                ("never", "原记录未见"),
                ("tied", "仅同刻"),
                ("recoverable", "卡外早期"),
                ("visible", "卡上可查"),
            ]:
                if h[k][key]:
                    signals.append(title + " " + "、".join(h[k][key]))
            r["cases"].append(
                dict(
                    text=m["content"],
                    s=m["mean4"],
                    n=m["tokens"],
                    tag=mark.get("mark", ""),
                    note=mark.get("note", ""),
                    check=marks.get(mark.get("mark"), "含图，未判数学对错"),
                    scores=[m["scores"][z] for z in KEYS] if m["scores"] else [],
                    evidence=signals,
                    past=past[i][k]["mark"],
                    past_note=past[i][k]["note"],
                    outside=bool(h[k]["outside"]),
                )
            )
        records.append(r)
    for r in records:
        r["same"] = [v["i"] for v in records if v["i"] != r["i"] and v["q"] == r["q"]]
        r["matched"] = [
            v["i"]
            for v in records
            if v["i"] in r["same"]
            and r["prediction"] == v["prediction"]
            and r["strategy"] == v["strategy"]
        ]
    payload = dict(
        records=records,
        main=[stats["groups"][k]["avg"]["mean4"] for k in ALL],
        contrasts=[stats["pairs"][k]["mean4"] for k in ("b-a", "b-start", "a-start")],
    )
    template = (
        __import__("pathlib").Path(__file__).with_name("viewer.html").read_text("utf8")
    )
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    with (root / "三组首答对照.html").open("x", encoding="utf8") as f:
        f.write(template.replace("/*payload*/", data))


if __name__ == "__main__":
    page(sys.argv[1])
