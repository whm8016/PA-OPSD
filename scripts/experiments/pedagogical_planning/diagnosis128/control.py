"""Verify actual updates, replay upstream public inputs and grade Diagnosis offline."""

import os, sys, traceback, shutil
from .run import ROOT, b, INITIAL, remote
from ..structure128 import score


def checked(src):
    assert (src / "status").read_text() == "complete"
    ret = b.load(src / "returned.json")
    assert ret["exit"] == 0
    for f, h in ret["files"].items():
        assert b.sha(src / f) == h
    return ret


def audit(out, source):
    src = ROOT / source
    checked(src)
    res = src / "result"
    cfg = b.load(src / "payload/config.json")
    start = b.load(res / "start.json")
    assert (
        start["cfg"] == cfg
        and start["initial"] == INITIAL
        and len(start["layers"]) == 224
    )
    tr = b.load(src / "payload/train.json")
    n = 4 if cfg["short"] else 128
    assert (
        len(tr) == n and cfg["accum"] == 4 and cfg["lr"] == 6e-5 and not cfg["resume"]
    )
    update = b.load(res / "update.json")
    reload = b.load(res / "reload.json")
    assert (
        update["base_unchanged"] and update["steps"] == n // 4 and update["delta"] > 0
    )
    assert (
        update["initial"] == INITIAL != update["final"] == reload["reloaded"]
        and reload["effective_delta"] > 0
    )
    steps = list(b.rows(res / "steps.jsonl"))
    assert len(steps) == n // 4 and all(
        v["lr"] == 6e-5 and v["grad"] > 0 for v in steps
    )
    keys = list(cfg["trace_labels"].values())
    for j, (r, x, l) in enumerate(
        zip(tr, b.rows(res / "decision.jsonl"), b.rows(res / "loss.jsonl"), strict=True)
    ):
        assert x["i"] == l["i"] == r["i"] and x["step"] == j // 4
        assert x["position"] == len(r["prompt"]) + x["k"] - 1
        assert r["tokens"][x["k"]] == x["target"] and x["target"] in keys
        assert x["k"] == r["mask"].index(r["fields"].index("diagnosis"))
    if cfg["short"]:
        for x, g, d in zip(
            b.rows(res / "decision.jsonl"),
            b.rows(res / "first_grad.jsonl"),
            b.rows(res / "direct.jsonl"),
            strict=True,
        ):
            assert x["i"] == g["i"] == d["i"] and min(d["grad"].values()) > 0
            assert all(
                (v < 0 if k == x["target"] else v > 0)
                for k, v in zip(keys, g["grad"], strict=True)
            )
    else:
        ref = (
            "prior_short01"
            if cfg["mode"] == "reason_full"
            else ("short04" if cfg.get("checkpoint") else "short01")
        )
        assert list(b.rows(res / "decision.jsonl"))[:4] == list(
            b.rows(ROOT / ref / "result/decision.jsonl")
        )
    if cfg.get("checkpoint"):
        snap = list(b.rows(res / "snapshots.jsonl"))
        assert snap[-1]["signature"] == update["final"] and snap[-1]["step"] == n // 4
    return dict(
        passed=True,
        source=source,
        update=update,
        reload=reload,
        steps=len(steps),
        first=steps[0],
        last=steps[-1],
    )


def serve(out, source, check):
    assert os.environ["PYTHONHASHSEED"] == "0"
    b.official()
    src = ROOT / source
    ret = checked(src)
    a = b.load(ROOT / check / "check.json")
    assert (
        a["passed"]
        and a["source"] == source
        and a["update"] == b.load(src / "result/update.json")
    )
    short = a["steps"] == 1
    assert short or a["steps"] == 32
    n = 2 if short else 140
    ref = b.ROOT / "official01/payload"
    cfg = b.load(ref / "config.json")
    p = out / "payload"
    p.mkdir()
    for name, h in cfg["files"].items():
        f = ref / name
        if name.startswith("adapter_"):
            f = src / "result/adapter" / name
            h = ret["files"]["result/adapter/" + name]
        elif name.endswith(".py") and name != "worker.py":
            assert b.sha(b.UP / name) == h
        assert b.sha(f) == h
        if name in ("queries.jsonl", "inputs.jsonl") and short:
            (p / name).write_bytes(
                b"".join(f.read_bytes().splitlines(keepends=True)[:n])
            )
        else:
            shutil.copy(f, p)
    assert set(cfg["ids"]) == set(b.load(b.ROOT / "data01/panel.json")["dev"])
    ids = {v["_key"]: cfg["ids"][v["_key"]] for v in b.rows(p / "inputs.jsonl")}
    assert len(ids) == n and all(
        set(q) == {"_key", "memory"} and all(set(m) == {"query"} for m in q["memory"])
        for q in b.rows(p / "queries.jsonl")
    )
    b.save(out / "samples.json", ids)
    b.save(
        p / "config.json",
        dict(ids=ids, source=source, files={f.name: b.sha(f) for f in p.iterdir()}),
    )
    remote(out, p, "pilot" if short else "full")
    return dict(n=n, source=source)


def read(out, source):
    checked(ROOT / source)
    score.ROOT = ROOT
    # score.check uses the old panel relative to ROOT. Supply it via explicit panel argument.
    score.check(out, source, panel=b.ROOT / "data01/panel.json")
    d = b.load(out / "results.json")
    assert d["api"] == 0 and d["n"] == len(b.load(ROOT / source / "samples.json"))
    return dict(n=d["n"], api=0, pred=b.sha(ROOT / source / "result/pred.jsonl"))


if __name__ == "__main__":
    tag, action, *args = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        v = {"audit": audit, "serve": serve, "read": read}[action](out, *args)
        b.save(out / "check.json", v)
        (out / "status").write_text("complete")
        print(v)
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
