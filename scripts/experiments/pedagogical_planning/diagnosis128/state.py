"""Summarize time and mathematical support without a learned classifier."""

from collections import Counter
import sys, shutil, traceback, json
from ..qwen_md.prepare import PRIOR, TABLE, dt
from .run import ROOT, b, D


def visible(h):
    cur = h[-1]
    assert len(h) == 200 and not cur["ok"] and all(dt(e) <= dt(cur) for e in h)
    past = [e for e in h[:-1] if dt(e) < dt(cur)]
    tags = set(cur["tags"])
    rel = [e for e in past if tags.intersection(e["tags"])]

    def counts(events):
        good = [e for e in events if e["ok"]]
        latest = max((dt(e) for e in good), default=None)
        gap = (dt(cur) - latest).days if latest else None
        return dict(
            n=len(events),
            correct=len(good),
            days=gap,
            latest=sorted(set(e["q"] for e in good if dt(e) == latest)),
        )

    return dict(
        current=cur["q"],
        cutoff=cur["time"],
        image="-image_" in cur["body"],
        tied=199 - len(past),
        any_tag=counts(rel),
        leaf=counts([e for e in rel if cur["tags"][-1] in e["tags"]]),
        same_path=counts([e for e in rel if cur["tags"] == e["tags"]]),
        repeat=counts([e for e in past if e["q"] == cur["q"]]),
    )


def data():
    public = PRIOR / "data01/public.jsonl"
    files = b.load(b.LAST / "config.json")["inputs"]
    for p in [public, TABLE / "train420.jsonl", TABLE / "pairs.jsonl", b.TOK]:
        assert b.sha(p) == files[str(p)]
    ids = b.load(D / "panel.json")
    sid = set(ids["fit"] + ids["dev"])
    meta = {r["id"]: r for r in b.rows(b.LAST / "local_only.jsonl") if r["id"] in sid}
    hist = {v["id"]: v["hist"] for v in b.rows(public) if v["id"] in sid}
    assert len(meta) == len(hist) == 268 and set(hist) == set(meta) == sid
    return ids, meta, hist


def report(out):
    ids, meta, hist = data()
    tok = b.Tokenizer.from_file(str(b.TOK))
    train = b.load(D / "train.json")
    aux = b.load(D / "students.json")
    assert [r["i"] for r in train] == [r["i"] for r in aux]
    sel = {
        r["sample_id"]: r
        for r in b.rows(TABLE / "train420.jsonl")
        if r["sample_id"] in ids["fit"]
    }
    assert len(sel) == 128
    summary = {}
    for split in ("fit", "dev"):
        values = []
        with (out / (split + ".jsonl")).open("x", encoding="utf8") as f:
            for j, k in enumerate(ids[split]):
                v = visible(hist[k])
                m = meta[k]
                assert v["current"] == m["q"]
                v.update(i=m["i"], gold=m["diagnosis"])
                if split == "fit":
                    r = train[j]
                    s = tok.decode(aux[j]["prompt"])
                    t = tok.decode(r["tokens"])
                    y = json.loads(t)
                    assert v["gold"] == y["diagnosis"] and v["i"] == r["i"]
                    pos = r["mask"].index(r["fields"].index("diagnosis"))
                    cost = r["weights"]["diagnosis"] / r["mask"].count(
                        r["fields"].index("diagnosis")
                    )
                    v.update(
                        has_days="天" in y["reason"],
                        variation="变式" in y["reason"],
                        state_gap="间隔" in s,
                        state_precomputed_days="天前" in s,
                        successes=sel[k]["eligible"],
                        seen_success=sorted(
                            set(sel[k]["eligible"])
                            & {e["q"] for e in m["slots"] if e["ok"]}
                        ),
                        prefix=pos,
                        first_token_weight=cost,
                        first_id=r["tokens"][pos],
                    )
                b.line(f, v)
                values.append(v)

        def describe(rows):
            z = dict(
                n=len(rows),
                image=sum(r["image"] for r in rows),
                any_ties=sum(bool(r["tied"]) for r in rows),
            )
            for name in ("any_tag", "leaf", "same_path"):
                z[name] = Counter(
                    "none"
                    if r[name]["days"] is None
                    else "over4"
                    if r[name]["days"] > 4
                    else "0to4"
                    for r in rows
                )
            if split == "fit":
                z.update(
                    {
                        k: sum(bool(r[k]) for r in rows)
                        for k in (
                            "has_days",
                            "variation",
                            "state_gap",
                            "state_precomputed_days",
                            "successes",
                            "seen_success",
                        )
                    }
                )
                z["first_weight"] = Counter(
                    round(r["first_token_weight"], 5) for r in rows
                )
            return z

        summary[split] = {
            l: describe([r for r in values if r["gold"] == l or l == "all"])
            for l in ["all", *b.LABELS]
        }
    b.save(out / "summary.json", summary)
    print(summary["fit"]["all"])
    for s in summary:
        print(s, [summary[s][k]["any_tag"] for k in b.LABELS])


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        report(out)
        (out / "status").write_text("complete")
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        (out / "status").write_text("failed")
        raise
