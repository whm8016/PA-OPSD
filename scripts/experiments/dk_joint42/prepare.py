from collections import Counter

from . import (
    DEV,
    FROZEN,
    OLD,
    PANEL,
    PIN,
    SRC,
    START,
    TEACHER,
    G,
    H,
    R,
    card,
    dump,
    header,
    lines,
    prior_rows,
    qid,
    read,
    rows,
    sha,
)


def match(fit, demo, source):
    out = []
    for a, b, s in zip(fit, demo, source, strict=True):
        assert set(a) == {"id", "public", "prediction", "content", "teacher"}
        assert set(b) == set(a) - {"teacher"}
        assert a["id"] == b["id"] == s["id"] and s["i"] == len(out)
        assert all(a[k] == b[k] for k in ("public", "prediction"))
        assert b["content"] == (s["text"] if s["used"] else a["content"])
        assert bool(a["content"] != b["content"]) == s["used"]
        assert a["teacher"][1]["content"].startswith(
            a["public"][1]["content"] + "\n教师备课"
        )
        out.append({**a, "content": b["content"]})
    return out


def baseline(dev):
    u = read(H / "usage.json")
    assert u["upstream"] == "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    assert (
        u["judge"] == "deepseek-v4-flash"
        and u["endpoint"] == "https://myai.bupt.edu.cn/llm-gw/v1"
    )
    scored = {(a["id"], a["hash"]): a for a in rows(H / "audited.jsonl")}
    result = []
    for x, y, z in zip(dev, rows(FROZEN), rows(H / "paired.jsonl"), strict=True):
        assert (x["id"], x["prediction"]) == (y["id"], y["prediction"])
        assert str(z["q"]) == qid(x) and z["i"] == len(result) + 1
        w = scored[x["id"], z["actions"]["full"]]
        assert w["content"].strip() == y["content"].strip()
        assert (
            sum(
                w["score"][k + "_score"]
                for k in ("history", "strategy", "coherence", "comprehension")
            )
            / 4
            == z["scores"]["full"]
        )
        result.append(dict(**y, scores=w["score"], key=w["hash"], origin=w["origin"]))
    assert (
        len(result) == 140
        and abs(
            sum(
                sum(s["scores"].values()) - s["scores"]["overall_score"] for s in result
            )
            / 560
            - 3.1910714285714286
        )
        < 1e-10
    )
    return result


def prepare():
    for f, h in PIN.items():
        assert sha(f) == h, f
    st = read(PANEL)
    assert sha(PANEL) == read(OLD / "plan.json")["panel"]
    tr, olddev = prior_rows()
    a = rows(OLD / "joint.jsonl")
    flags = rows(OLD / "demo_source.jsonl")
    assert [{k: x[k] for k in y} for x, y in zip(tr, a, strict=True)] == a
    b = match(a, rows(OLD / "demo.jsonl"), flags)
    assert sum(s["used"] for s in flags) == 115
    dev = rows(DEV)
    assert [x["id"] for x in a] == st["fit"] and len(set(st["fit"])) == 128
    assert len({x["id"] for x in dev}) == 140 and set(st["dev"]) == {
        x["id"] for x in dev
    }
    assert [
        i + 1 for i, (x, y) in enumerate(zip(dev, olddev, strict=True)) if x != y
    ] == [46, 136]
    cfg = read(G / "uniform/config.json")
    assert (
        cfg["parent"] == TEACHER
        and len(set(cfg["ids"])) == 420
        and set(st["fit"]) <= set(cfg["ids"])
    )
    assert [x["id"] for x in dev] == cfg["dev"]
    assert not {k.split("|")[0] for k in cfg["ids"]} & {
        k.split("|")[0] for k in cfg["dev"]
    }
    assert not set(map(qid, a)) & set(map(qid, dev))
    assert len(set(map(qid, a))) == 57 and len(set(map(qid, dev))) == 92
    for x in a + dev:
        t = header(x).split("时间: ")[-1].splitlines()[0]
        assert all(
            z.split("时间: ")[-1].splitlines()[0] < t for z in card(x)["可引用历史"]
        )
        assert x["prediction"] in x["public"][1]["content"]
    hist = baseline(dev)
    assert all(set(x) == {"public", "prediction", "id"} for x in dev)
    plan = dict(
        start=START,
        teacher=TEACHER,
        fit=128,
        dev=140,
        fit_qids=57,
        dev_qids=92,
        seed=42,
        a="reference CE",
        b="DK CE 115, reference fallback 13",
        kl="frozen SFT420 forward, first8 weight3, other1",
        ce=0.5,
        kl_factor=0.5,
        batch=4,
        steps=32,
        lr=5e-5,
        optimizer="fresh AdamW, decay 0",
        rollout=[192, 0.8, 0.95],
        dev_decode="greedy 192 batch4, joint42 original input incl earlier repeats #46 #136",
        train_repeat_removed=[43],
        no_sealed=True,
        no_new_demonstrations=True,
        content_max=300,
        retry_max=20,
        primary="B vs A, paired Content mean4, 92 question clusters seed42 20000",
        incumbent="B vs frozen 3.191071 and A vs frozen, require both B comparisons positive for improvement; report intervals",
        history_origins=dict(Counter(x["origin"] for x in hist)),
        panel=sha(PANEL),
        source={str(f): v for f, v in PIN.items()},
        gpu=sha(SRC / "gpu.py"),
    )
    items = {
        "a.jsonl": a,
        "b.jsonl": b,
        "dev.jsonl": dev,
        "baseline.jsonl": hist,
        "sources.jsonl": flags,
    }
    for k, v in items.items():
        lines(R / k, v)
    plan["files"] = {k: sha(R / k) for k in items}
    dump(R / "plan.json", plan)
    print(
        "frozen",
        sha(R / "plan.json"),
        len(a),
        len(b),
        len(dev),
        plan["history_origins"],
    )
