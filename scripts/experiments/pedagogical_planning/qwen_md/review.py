"""Local only. No retries, normalization of malformed replies, or semantic judge."""

import json, sys, shutil, traceback
from tokenizers import Tokenizer
from .job import ROOT, gate_prompt, target
from .prepare import TOK, LABELS, load, save, rows, sha, line


def assess(r, z, gate=False):
    t = z["text"].strip()
    rec = dict(
        i=z["i"],
        step=z["step"],
        split=r["split"],
        cluster=r["cluster"],
        task=z["task"],
        ended=z["ended"],
        text=t,
    )
    if z["task"] == "memory":
        try:
            a = json.loads(t)
            assert (
                isinstance(a, list)
                and len(a) == 3
                and all(isinstance(x, str) and x.strip() for x in a)
            )
        except (ValueError, AssertionError):
            a = [""] * 3
        ix = [r["order"].index(j) for j in range(3)]
        return dict(
            **rec,
            valid=bool(a[0]),
            em=[bool(a[j]) and a[j].strip() == r["memory"][j].strip() for j in ix],
        )
    ls = t.splitlines()
    ev, d = (x.strip() for x in ls) if len(ls) == 2 else ("", "")
    if gate:
        ev, d = "", ""
        if len(ls) == 3:
            g, v, d = [x.strip() for x in ls]
            if g == "有" and v not in ("无", "跳过"):
                ev = v
            if g == "无" and v == "跳过":
                ev = "无"
    slots = {x["code"]: x for x in r["slots"]}
    v = ev.split()
    selected = (
        slots.get(v[0])
        if len(v) == 3 and v[1] in ("同构", "变式") and v[2] in ("对", "错")
        else None
    )
    fact = bool(selected and bool(selected["ok"]) == (v[2] == "对"))
    valid = ev == "无" or bool(selected)
    ok = None if r["valid"] is None else ev in (r["valid"] or ["无"])
    return dict(
        **rec,
        valid=valid and d in LABELS,
        ev=ev,
        slot=selected,
        correct_fact=fact,
        offered=ev not in ("无", ""),
        reviewed=ok,
        available=bool(r["valid"]) if ok is not None else None,
        ref=r["valid"],
        gold=r["diagnosis"],
        d=d,
        hit=d == r["diagnosis"],
    )


def summary(a):
    n = len(a)
    v = dict(n=n, valid=sum(x["valid"] for x in a), stopped=sum(x["ended"] for x in a))
    if a[0]["task"] == "memory":
        return dict(**v, exact=[sum(x["em"][j] for x in a) for j in range(3)])
    mat = [
        [
            sum(
                x["gold"] == k and (x["d"] if x["d"] in LABELS else "invalid") == z
                for x in a
            )
            for z in LABELS + ["invalid"]
        ]
        for k in LABELS
    ]
    f1 = [2 * r[i] / max(1, sum(r) + sum(u[i] for u in mat)) for i, r in enumerate(mat)]
    return dict(
        **v,
        correct=sum(x["hit"] for x in a),
        macro=sum(f1) / 4,
        f1=f1,
        support=[sum(r) for r in mat],
        recall=[r[i] / sum(r) if sum(r) else None for i, r in enumerate(mat)],
        matrix=mat,
        offers=sum(x["offered"] for x in a),
        facts=sum(x["correct_fact"] for x in a),
        verified=sum(x["reviewed"] is True for x in a)
        if a[0]["reviewed"] is not None
        else None,
        positive=sum(x["available"] is True for x in a)
        if a[0]["reviewed"] is not None
        else None,
        recovered=sum(x["available"] is True and x["reviewed"] for x in a)
        if a[0]["reviewed"] is not None
        else None,
    )


def run(p, out):
    d = ROOT / ("data03" if sys.argv[1] in ("short01", "short02") else "data04")
    t = p / "result"
    payload = p / "payload"
    assert load(p / "returned.json")["exit"] == 0
    u = load(t / "update.json")
    cfg = load(payload / "config.json")
    m = load(p / "samples.json")
    assert (
        sha(d / "local_only.jsonl") == m["manifest"]["labels"]
        and sha(d / "public.jsonl") == m["manifest"]["source"]
    )
    assert cfg == load(t / "start.json")["cfg"] and all(
        sha(payload / k) == h for k, h in cfg["files"].items()
    )
    assert u["delta"] > 0 and u["base_unchanged"] and u["initial"] != u["final"]
    raw = list(rows(d / "public.jsonl"))
    refs = list(rows(d / "local_only.jsonl"))
    tok = Tokenizer.from_file(str(TOK))
    gate = cfg.get("gate", False)
    assert set(m["train"]).isdisjoint(m["test"])
    for subset in ("train", "test"):
        data = load(payload / (subset + ".json"))
        assert {x["i"] for x in data} == set(m[subset])
        for x in data:
            ids = raw[x["i"]]["prompts"][x["task"]]
            assert x["prompt"] == (
                gate_prompt(tok, ids) if gate and x["task"] != "memory" else ids
            )
            r = refs[x["i"]]
            if subset == "test":
                assert set(x) == {"prompt", "task", "i"} and r["split"] in (
                    "dev",
                    "hold",
                )
            else:
                assert (
                    r["split"] == "fit"
                    and len(x["tokens"]) == len(x["mask"])
                    and x["tokens"][-1] == 151645
                )
                text = tok.decode(x["tokens"][:-1])
                if x["task"] == "memory":
                    assert json.loads(text) == r["memory"]
                elif gate:
                    expected = ("有\n" + r["valid"][0]) if r["valid"] else "无\n跳过"
                    assert text == expected + "\n" + r["diagnosis"]
                else:
                    assert text == (r["valid"] or ["无"])[0] + "\n" + r["diagnosis"]
                assert all(
                    x[k] == v for k, v in target(tok, r, x["task"], gate).items()
                )
    steps = list(rows(t / "steps.jsonl"))
    loss = list(rows(t / "loss.jsonl"))
    assert (
        len(loss)
        == len(m["train"]) * 2
        == len(steps) * cfg["accum"]
        == u["steps"] * cfg["accum"]
    )
    if cfg["short"]:
        grads = list(rows(t / "grads.jsonl"))
        if gate:
            assert {
                bool(refs[z["i"]]["valid"])
                for z in grads
                if z["field"] == "available" and z["lora_grad"] > 0
            } == {False, True}
        assert {z["field"] for z in grads if z["lora_grad"] > 0} == {
            "format",
            "diagnosis",
            "evidence",
            "a1",
            "a2",
            "a3",
        } | ({"available"} if gate else set())
    keys = {
        (step, i, k)
        for step in ([0, u["steps"]] if cfg["before"] else [u["steps"]])
        for i in m["test"]
        for k in ("raw", "state", "memory")
    }
    groups = {}
    with (out / "checked.jsonl").open("x", encoding="utf8") as f:
        for z in rows(t / "outputs.jsonl"):
            keys.remove((z["step"], z["i"], z["task"]))
            ids = z["tokens"]
            assert (
                z["ended"] == (ids[-1] == 151645)
                and tok.decode(
                    ids[:-1] if z["ended"] else ids, skip_special_tokens=False
                )
                == z["text"]
            )
            v = assess(refs[z["i"]], z, gate)
            line(f, v)
            key = f"{z['step']}_{v['split']}_{z['task']}"
            groups.setdefault(key, []).append(v)
    assert not keys
    stats = {k: summary(g) for k, g in groups.items()}
    save(out / "metrics.json", dict(labels=LABELS, api=0, update=u, stats=stats))
    print(stats)


if __name__ == "__main__":
    p = ROOT / sys.argv[1]
    out = ROOT / sys.argv[2]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        run(p, out)
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
    (out / "status").write_text("complete")
