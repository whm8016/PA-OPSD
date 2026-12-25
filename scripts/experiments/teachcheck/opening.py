"""Post hoc: identical prefix probability and actual rollout exposure, no new model runs."""
from . import R, rows, read, dump, lines, sha
from .train import paths
from ..tutor_evolve20.lesson import engine
import numpy as np
import sys


def run(dest):
    dest.mkdir()
    tok = engine()
    prefix = tok.encode("小同学，").ids
    cue, = tok.encode("刚才").ids
    assert len(prefix) == 3 and tok.decode(prefix + [cue]) == "小同学，刚才"
    probe_file = R / "p0_full01/result/scores.jsonl"
    origin = rows(probe_file)
    assert len(origin) == 128 and read(R / "p0_full01/verified.json")["steps"] == 0
    _, full = paths("train01")
    files = {k: f / "result/rollouts.jsonl" for k, f in full.items()}
    trace = {k: rows(f) for k, f in files.items()}
    assert all(len(group) == len(origin) for group in trace.values())
    out = []
    for i, x in enumerate(origin):
        h = x["probes"]["history"]
        row = dict(person=i+1, id=x["id"], qid=x["qid"], selected=h["pre"] == prefix,
                   history_pos=h["pos"], forward={}, rollout={})
        if row["selected"]:
            assert h["pos"] == 3 and x["tokens"][:3] == prefix
            for a, v in h["variants"].items():
                found = [z for z in v["anchors"] + v["top"] if z["token"] == cue]
                assert found and max(abs(t["p"]-found[0]["p"]) for t in found) < 1e-8
                row["forward"][a] = dict(p=found[0]["p"], first=v["candidate"] == cue)
        for a in trace:
            z = trace[a][i]
            assert z["id"] == x["id"] and z["prompt"] == x["prompt"]
            assert z["gold"] == trace["A"][i]["gold"]
            row["ce_prefix"] = z["gold"][:3] == prefix
            row["ce_opening"] = z["gold"][:4] == prefix + [cue]
            if a == "A":
                continue
            assert z["teacher"] == (x["prompt"] if a == "B" else x["teacher_tokens"])
            same = z["tokens"][:3] == prefix
            row["rollout"][a] = dict(prefix=same, opening=z["tokens"][:4] == prefix + [cue],
                                    fourth_logit_grad_norm=z["kl_gradient"][3] if same else None)
        out.append(row)
    selected = [r for r in out if r["selected"]]
    q, ix = np.unique([r["qid"] for r in selected], return_inverse=True)
    p = {a: np.array([r["forward"][a]["p"] for r in selected]) for a in "ABC"}
    idx = np.random.default_rng(42).integers(len(q), size=(20000, len(q)))
    counts = np.bincount(ix)[idx].sum(1)
    pairs = {}
    for a, b in ["CA", "CB"]:
        d = p[a] - p[b]
        boot = np.bincount(ix, weights=d)[idx].sum(1) / counts
        pairs[a+b] = dict(mean=float(d.mean()), higher=int(sum(d>0)), lower=int(sum(d<0)),
                          ci=np.quantile(boot, [.025, .975]).tolist())
    mentions = {k:sum("刚才" in tok.decode(x[k]) for x in origin)
                for k in ["prompt", "old_teacher_tokens", "teacher_tokens"]}
    summary = dict(n=len(out), selected=len(selected), questions=len(q), token=cue, mentions=mentions,
                   prefix=prefix, seed=42, n_boot=20000,
                   conditional_p={a:float(v.mean()) for a,v in p.items()},
                   conditional_top={a:sum(r["forward"][a]["first"] for r in selected) for a in p},
                   pairs=pairs, ce_prefix=sum(r["ce_prefix"] for r in out),
                   ce_opening=sum(r["ce_opening"] for r in out),
                   train={a:{k:sum(r["rollout"][a][k] for r in out)
                             for k in ["prefix", "opening"]} for a in "BCD"},
                   inputs={k:sha(f) for k,f in dict(probe=probe_file, **files).items()},
                   api=0, updates=0)
    lines(dest / "per_person.jsonl", out)
    dump(dest / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    run(R / sys.argv[1])
