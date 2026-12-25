"""Offline D/P/O reconstruction. Run on the signed, fixed 128-person probes only."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

BASE = Path(__file__).resolve().parents[4] / "outputs/pa_opsd"
D, P, O = [BASE / f"tutor_{m}20_20261220_r1" for m in ("harness", "prune", "order")]
MODEL = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"
KEYS = ("digit", "first_off_allowed", "first_off_sampled", "math_margin",
        "math_win", "observed_p", "observed_signed")
F = ("visible_wrong", "off_missing", "off_equal")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def load(root):
    exp = root / "probe01"
    plan = read(exp / "plan.json")
    rec = read(exp / "verified.json")
    rep = read(exp / "result/done.json")
    assert not rec["smoke"] and rec["passed"] and rep["n"] == 128
    assert plan["seed"] == rep["seed"] == 42
    assert rep["deterministic"] and rep["first_logits_equal"]
    assert rec["teacher"] == rep["teacher"] == MODEL
    assert all(not rep[x] for x in ("steps", "updates", "backwards", "api", "trainable_during_probe"))
    assert not plan["uses_sealed"] and not plan["eval_people"]
    assert sha(exp / "result/scores.jsonl") == rec["sha"] == rep["scores_sha"]
    assert sha(exp / "plan.json") == rec["plan"]
    assert sha(exp / "panel.jsonl") == rec["panel"]
    assert sha(exp / "payload/gpu.py") == sha(D / "probe01/payload/gpu.py")
    panels = rows(exp / "panel.jsonl")
    ids = [x["id"] for x in panels]
    assert ids == plan["fit_ids"] and len(set(ids)) == 128
    assert not set(ids) & set(plan["dev_ids"])
    raw = rows(exp / "result/scores.jsonl")
    smoke = root / "probe_smoke01"
    assert read(smoke / "verified.json")["passed"]
    assert raw[:4*len(rep["arms"])] == rows(smoke / "result/scores.jsonl")
    by = defaultdict(dict)
    for item in raw:
        p = panels[item["row"]]
        assert item["id"] == p["id"]
        assert item["trajectory"] == p["trajectory"]
        assert item["math_prefix"] == p["choice"]["tokens"]
        assert len(item["prompt"]) == p["lengths"][item["arm"]]
        assert item["arm"] not in by[item["id"]]
        by[item["id"]][item["arm"]] = item
    assert all(list(by[u]) == rep["arms"] for u in ids)
    return panels, by, {k: rep[k] for k in ("n", "unique", "forwards", "seconds", "scores_sha")}


def stats(items, by_person=False):
    """Each question (or person) gets weight one, with resampling of stem clusters."""
    cells = defaultdict(list)
    for i, (x, v) in enumerate(items):
        cells[(x["cluster"], i if by_person else x["q"])].append(v)
    sums = defaultdict(list)
    for (cluster, _), data in cells.items():
        sums[cluster].append(mean(data))
    keys = sorted(sums)
    n = len(keys)
    num = np.array([sum(sums[k]) for k in keys])
    den = np.array([len(sums[k]) for k in keys])
    sizes = np.random.default_rng(42).multinomial(n, [1/n]*n, size=5000)
    samples = (sizes @ num) / (sizes @ den)
    return [float(sum(num)/sum(den)), *map(float, np.quantile(samples, [0.025, 0.975]))]


def report(group, query):
    assert group
    items = [(x, query(x)) for x in group]
    return {
        "n": len(group), "questions": len({x["q"] for x in group}),
        "clusters": len({x["cluster"] for x in group}),
        "digits": sum(x["digits"] > 0 for x in group),
        "q": stats(items), "person": stats(items, True),
        "plus": sum(z > 0 for _, z in items),
        "minus": sum(z < 0 for _, z in items),
        "same": sum(z == 0 for _, z in items),
    }


def verify_stats(out, published, key):
    for unit, start in (("q", ""), ("person", "person_")):
        assert math.isclose(out[unit][0], published[start+"mean"][key], abs_tol=1e-12)
        if start+"ci95" in published:
            assert np.allclose(out[unit][1:], published[start+"ci95"][key], atol=1e-12, rtol=0)


def values(panel, row, label, scope):
    ds = row["digits"]
    for m, y in zip(panel["citation"]["path"], ds, strict=True):
        assert m["valid"] == y["ids"] and m["index"] == y["index"]
        assert row["trajectory"][y["index"]] == m["observed"]
    fail = scope in F
    if fail:
        i = ds[-1]["index"]
        assert row["trajectory"][i] not in ds[-1]["ids"]
    marker = label["anchor"]
    val = 0
    if marker:
        ix = slice(marker["begin"], marker["end"])
        assert row["trajectory"][ix] == marker["ids"]
        val = math.exp(sum(row["sampled_logp"][ix]))
    margin = row["choice"]["yes"] - row["choice"]["no"]
    assert math.isclose(margin, row["choice"]["margin"], abs_tol=1e-6)
    return dict(digit=mean(y["mass"] for y in ds) if ds else 0,
                first_off_allowed=ds[-1]["mass"] if fail else 0,
                first_off_sampled=math.exp(row["sampled_logp"][i]) if fail else 0,
                math_margin=margin, math_win=int(margin > 0), observed_p=val,
                observed_signed=val * {"right": 1, "wrong": -1, "none": 0, "image": 0}[label["label"]])


def equal_record(a, b):
    return all(a[k] == b[k] for k in a if k != "source") and a.keys() == b.keys()


def check_order(left, right, arm):
    a = left["messages"][arm]
    b = right["messages"][arm]
    assert a[:-1] == b[:-1]
    orig = a[-1]["content"].split("\n")
    flipped = b[-1]["content"].split("\n")
    j = orig.index("学情记录")+1
    part = json.loads(orig[j])
    part["可引用历史"].reverse()
    assert part == json.loads(flipped[j])
    assert orig[:j] + orig[j+1:] == flipped[:j] + flipped[j+1:]


def reconstruct():
    d, dr, ds = load(D)
    p, pr, ps = load(P)
    o, oraw, os = load(O)
    lock = read(D/"observed02/frozen.json")
    assert sha(D/"observed02/labels.jsonl") == lock["labels"]
    labels = rows(D/"observed02/labels.jsonl")
    assert sha(O/"position01/rows.jsonl") == read(O/"position01/plan.json")["members"]
    old = rows(O/"position01/rows.jsonl")
    signed = read(O/"combine01/verified.json")
    assert signed["passed"]
    for file, digest in signed["files"].items():
        assert sha(O/"combine01"/file) == digest
    av = rows(O/"combine01/average.jsonl")
    ix = rows(O/"combine01/interaction.jsonl")
    exact = []
    out = []
    replay_d = replay_o = 0
    for a, x, y, label, avg, effect in zip(d, p, o, labels, av, ix, strict=True):
        u = x["id"]
        assert label["id"] == u == avg["id"] == effect["id"]
        assert label["q"] == x["current"] == avg["q"] == effect["q"]
        for name in ("id", "cluster", "strict", "current", "choice", "citation", "trajectory"):
            assert a[name] == x[name] == y[name]
        assert x["lengths"] == y["lengths"]
        assert x["messages"]["public"] == y["messages"]["public"]
        for arm in pr[u]:
            if arm != "public":
                check_order(x, y, arm)
            if arm in dr[u]:
                assert equal_record(dr[u][arm], pr[u][arm])
                replay_d += 1
                if arm == "public" or len(x["records"]) == 1:
                    assert equal_record(dr[u][arm], oraw[u][arm])
                    replay_o += 1
        assert x["match"] == y["match"]
        assert x["records"].keys() == y["records"].keys()
        for q, rec in x["records"].items():
            assert rec["time"] < x["strict"]["cutoff"] and q != x["current"]
            assert y["records"][q] == dict(rec, position=len(x["records"])+1-rec["position"])
        pos = {}
        for arm in ("Wm", "Rm"):
            assert set(x["removed"][arm]) == set(y["removed"][arm])
            pos[arm] = sorted(c["records"][k]["position"] for c in (x,y) for k in x["removed"][arm])
        same = bool(pos["Wm"]) and pos["Wm"] == pos["Rm"]
        if same:
            exact.append(dict(ordinal=avg["ordinal"], positions=pos["Wm"], q=avg["q"],
                              cluster=avg["cluster"], scope=avg["scope"], measure=bool(avg["digits"])))
        r = {k: avg[k] for k in ("ordinal", "q", "cluster", "scope", "first", "digits", "label",
                                  "match", "lost_related", "removed", "lengths")}
        r.update(position_exact=same, rank=a["rank"], marker=label["anchor"], choice=a["choice"]["prefix"],
                 records=x["records"], yes=x["choice"]["yes"], no=x["choice"]["no"])
        for name, view in (("d", dr), ("forward", pr), ("reverse", oraw)):
            r[name] = {k: values(x, v, label, r["scope"]) for k, v in view[u].items()}
        for tag, known in (("average", avg), ("interaction", effect)):
            r[tag] = {}
            for arm in pr[u]:
                v = {}
                for k in KEYS:
                    f, b = r["forward"][arm][k], r["reverse"][arm][k]
                    v[k] = (f+b)/2 if tag=="average" else b-f
                    assert math.isclose(v[k], known["values"][arm][k], abs_tol=1e-12)
                r[tag][arm] = v
        out.append(r)
    assert exact == old and len(exact) == 72
    assert replay_d == 384 and replay_o == 180
    return out, dict(D=ds, P=ps, O=os, P_replays_D=replay_d, O_replays_D=replay_o,
                     exact_positions=len(exact), all_signed_metrics=len(out)*2*len(KEYS)*len(pr[u]))


def run(dest):
    material, check = reconstruct()
    save(dest/"checks.json", check)
    with (dest/"people.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for r in material:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n")
    results = read(O/"combine01/paired.json")["order"]
    orig = read(D/"probe01/paired.json")["contrasts"]
    sub = {
        "all": material,
        "distinct": [x for x in material if x["rank"]["near"] != x["rank"]["other"]],
        "matched": [x for x in material if x["match"]["count"]],
        "exact72": [x for x in material if x["position_exact"]],
        "exact_measured": [x for x in material if x["position_exact"] and x["digits"]],
        "matched_within_day_and_16": [
            x for x in material if x["match"]["count"] and x["match"]["length_gap"] <= 16
            and x["match"]["time_gap_seconds"] <= 86400*x["match"]["count"]
        ],
        "first_visible_wrong": [x for x in material if x["scope"] == "visible_wrong"],
        "first_off_card": [x for x in material if x["scope"] in ("off_missing","off_equal")],
        "first_success": [x for x in material if x["scope"] == "allowed"],
        "real_wrong": [x for x in material if x["label"] == "wrong"],
        "real_right": [x for x in material if x["label"] == "right"],
        "Wm_related": [x for x in material if x["lost_related"]["Wm"]],
        "Rm_related": [x for x in material if x["lost_related"]["Rm"]],
        "W_related": [x for x in material if x["lost_related"]["W"]],
    }
    assert len(sub["distinct"]) == 56 and len(sub["exact_measured"]) == 53
    combos = {}
    for name, group in sub.items():
        view = {}
        for tag in ("d","forward","reverse","average","interaction"):
            if tag == "d" and name not in ("all","distinct","first_visible_wrong","first_off_card"):
                continue
            src = orig if tag == "d" else results[tag]
            view[tag] = {}
            for pair, known in src.items():
                a,b = pair.split("_vs_")
                keys = ["digit", "observed_signed", "math_margin", "math_win"]
                if name in ("first_visible_wrong","first_off_card"):
                    keys += ["first_off_sampled","first_off_allowed"]
                if name not in ("all","distinct","first_visible_wrong","first_off_card") and pair not in (
                    "Wm_vs_Rm","W_vs_joint","select_vs_joint"):
                    continue
                dest_pair = {}
                for k in keys:
                    r = report(group,lambda x: x[tag][a][k]-x[tag][b][k])
                    direct = {"math_win":"correct","digit":"digit_mass","math_margin":"margin"}
                    if name in known and (tag!="d" or k in direct):
                        verify_stats(r,known[name],direct[k] if tag=="d" else k)
                    dest_pair[k]=r
                view[tag][pair]=dest_pair
        combos[name]=view
    save(dest/"contrasts.json",combos)
    direct = {}
    for name in ("all","exact72","first_success","first_visible_wrong","first_off_card"):
        group = sub[name]
        keys = ["digit","math_margin","observed_signed"]
        if name in ("first_visible_wrong","first_off_card"):
            keys += ["first_off_sampled","first_off_allowed"]
        direct[name]={arm:{k:report(group,lambda x:x["interaction"][arm][k]) for k in keys}
                      for arm in ("joint","select","W","Wm","Rm")}
    save(dest/"order_only.json", direct)
    save(dest/"verified.json", {
        "files": {z.name:sha(z) for z in dest.glob("*.json*") if z.name!="status.jsonl"},
        "source":sha(Path(__file__)), "rows":len(material), "primary":"See combine01",
        "limits":"Descriptive secondary checks except the position01 planned group. No new generation.",
        "units":"Raw probabilities and logits. q and person arrays are mean, lower and upper 95% cluster bootstrap limits.",
        "bootstrap":5000, "seed":42, "api":0, "gpu":0, "passed":True})
    print(check, flush=True)


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument("stage")
    stage=parser.parse_args().stage
    assert stage.startswith("review") and stage.isalnum()
    dest=O/stage
    dest.mkdir(exist_ok=False)
    def log(s):
        with (dest/"status.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps({"time":datetime.now().astimezone().isoformat(),"status":s})+"\n")
    log("start")
    try:
        run(dest)
    except BaseException as exc:
        log("failed "+repr(exc))
        raise
    log("pass")
