"""Pair the previously separate SFT420 runs and replay their official Content records."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .dk_teacher128 import card, dump, lines, qid, read, rows, sha, PANEL
from .dk_teacher128.compare import pair
from .tutor_loss20.grade import CFG, deck, replay
from .tutor_loss20.report import matrix, describe
from .correction22.initial import original
from .correction22.startpoint import legacy

ROOT = Path("outputs/pa_opsd")
DK = ROOT / "dk_teacher128_20261220_r1"
LOSS = ROOT / "tutor_loss20_20261220_r1"
PAPER = ROOT / "paper21_20261220_r1"
ZERO = ROOT / "correction22_20261220_r1/startscore01"
PROBE = ROOT / "teachcheck_20261221_r1"
JOBS = {
    "expert": DK / "continue01",
    "expert_kl": LOSS / "b1_fit01",
    "dk": PAPER / "demo_fit01",
    "dk_kl": PAPER / "jointdk_fit01",
}
SCORES = {
    "sft420": ZERO / "records.jsonl",
    "expert_kl": LOSS / "grades01/b1.jsonl",
    "dk": PAPER / "eval01/demo.jsonl",
    "dk_kl": PAPER / "eval02/jointdk.jsonl",
}


def check_runs(initial, parent):
    panel = read(PANEL)
    train = read(LOSS / "plan.json")
    assert train["deployment"] == parent["deployment"] == dict(batch=12, greedy=True, cap=192)
    assert train["fit_ids"] == panel["fit"] and train["dev_ids"] == panel["dev"]
    assert set(panel["fit"]) <= set(read(ROOT / "grounded_opd_bupt_20261215_r1/uniform/config.json")["ids"])
    assert len(set(panel["fit"])) == 128 and len(set(panel["dev"])) == 140
    outcomes = {"sft420": initial}
    traces = {}
    receipts = {}
    for key, job in JOBS.items():
        payload = job / "payload"
        bind = read(payload / "bind.json")
        assert not bind["smoke"] and bind["parent"] == parent["parent"]
        assert all(sha(payload / file) == digest for file, digest in bind["sha"].items())
        assert all(sha(job / file) == digest for file, digest in read(job / "returned.json")["files"].items())
        fit = rows(payload / "fit.jsonl")
        dev = rows(payload / "dev.jsonl")
        assert [x["id"] for x in fit] == panel["fit"] and [x["id"] for x in dev] == panel["dev"]
        assert len(set(map(qid, fit))) == 57 and not set(map(qid, fit)) & set(map(qid, dev))
        assert not {x["id"].split("|")[0] for x in fit} & {x["id"].split("|")[0] for x in dev}
        assert all(set(x) == {"id","public","prediction"} for x in dev)
        for x in fit + dev:
            time = x["public"][-1]["content"].split("学情记录")[0].split("时间: ")[-1].splitlines()[0]
            assert all(h.split("时间: ")[-1].splitlines()[0] < time for h in card(x)["可引用历史"])
        results = job / "result"
        done = read(results / "done.json")
        steps = rows(results / "steps.jsonl")
        assert done["steps"] == len(steps) == 32 and done["seed"] == 42
        assert done["teacher"] == parent["parent"] and all(x["updated"] for x in steps)
        assert all(x["base_equal"] for x in steps)
        traces[key] = rows(results / "rollouts.jsonl")
        assert [x["id"] for x in traces[key]] == panel["fit"]
        pred = rows(results / "responses.jsonl")
        assert read(job / "verified.json")["sha"] == sha(results / "responses.jsonl")
        for a, b in zip(initial, pred, strict=True):
            assert all(a[k] == b[k] for k in ["id","prompt","prediction"])
            assert len(b["tokens"]) <= 192
        assert "responses 12 " in (job / "remote.run.log").read_text(encoding="utf8", errors="replace")
        receipts[key] = dict(job=job.as_posix(), input=sha(payload / "bind.json"),
                             steps=len(steps), response=sha(results / "responses.jsonl"),
                             dev=sha(payload / "dev.jsonl"), deterministic=read(job / "verified.json").get("deterministic"))
        outcomes[key] = pred
    assert len({x["dev"] for x in receipts.values()}) == 1
    changed = 0
    for group in zip(*traces.values(), strict=True):
        ce, joint, dk, jointdk = group
        assert all(x["prompt"] == ce["prompt"] for x in group)
        assert joint["teacher"] == jointdk["teacher"]
        assert joint["gold"] == ce["tokens"] and jointdk["gold"] == dk["tokens"]
        assert all(all(x["keep"]) for x in (joint, dk, jointdk))
        for trace in (joint, jointdk):
            # The run stores the already scaled CE and computes weight from a float32 mask.
            assert abs(trace["weight"] - 0.5) <= 3e-8
            assert abs(trace["loss"] - (trace["ce"] + trace["weight"] * trace["kl"])) < 1e-10
        changed += ce["tokens"] != dk["tokens"]
    assert changed == 115
    return outcomes, receipts, [qid(x) for x in dev]


def grade(outcomes):
    sc, refs = deck.source()
    old = read(DK / "content/config.json")
    assert all(old[k] == v for k, v in CFG.items())
    for folder in (LOSS / "grades01", PAPER / "eval01", PAPER / "eval02", ZERO):
        assert read(folder / "verified.json")["config"] == CFG
    base_jobs = rows(ZERO / "sft.jsonl")
    cached, _ = legacy(outcomes["sft420"], base_jobs, sc)
    data = {}
    for arm, preds in outcomes.items():
        if arm == "expert":
            records = [dict(id=x["continue"]["id"], **x["continue"]["judgment"])
                       for x in rows(DK / "final01/responses.jsonl")]
        else:
            file = SCORES[arm]
            meta = read(file.parent / "verified.json")
            digest = meta["scores"] if arm == "sft420" else meta["results"][file.stem]["sha"]
            assert sha(file) == digest
            records = rows(file)
        for pred, ref, rec in zip(preds, refs, records, strict=True):
            assert pred["id"] == rec["id"] == ref["_key"]
            gold = sc._norm_text(ref["content"])
            text = sc._norm_text(pred["content"])
            assert rec["key"] == deck.bind(sc, text, gold)
            if arm == "expert":
                folder = DK / "content/calls"
                slot = rec["slot"]
            else:
                path = Path(rec["record"]["source"])
                assert sha(path) == rec["record"]["sha"]
                if path.name == "scores.jsonl":
                    assert cached[rec["id"], rec["key"]]["scores"] == rec["scores"]
                    continue
                folder = path.parent
                slot = path.name.split(".")[0]
            result = replay(sc, dict(key=rec["key"], slot=slot, pred=text, gold=gold), folder)
            assert result["scores"] == rec["scores"]
        data[arm] = matrix(records)
        assert np.isfinite(data[arm]).all()
    return data

def joint_review():
    # Agreement concerns the same one-token branch, not full deployment scores.
    count = Counter()
    reviews = [rows(PROBE / name / "paired.jsonl") for name in ("blind02", "second_summary01")]
    assert [x["id"] for x in reviews[0]] == read(PANEL)["fit"]
    for left, right in zip(*reviews, strict=True):
        assert left["id"] == right["id"]
        for a, b in zip(left["changes"], right["changes"], strict=True):
            assert all(a[k] == b[k] for k in ("pos","roles","same","assign"))
            count["positions"] += 1
            if a["same"] or a["assign"]["A"] == a["assign"]["C"]:
                count["same"] += 1
                continue
            def delta(c):
                votes = [c["judgements"][k] for k in "CA"]
                if any(not v or v[4] for v in votes):
                    return "unknown"
                passed = [int(v[:5] == [0,0,0,1,0]) for v in votes]
                return {1:"help", -1:"harm", 0:"tie"}[passed[0]-passed[1]]
            count[delta(a) + "_" + delta(b)] += 1
    return dict(count)


def main(dest):
    assert __debug__
    initial, parent = original()
    outcomes, receipts, questions = check_runs(initial, parent)
    scores = grade(outcomes)
    means = {k: describe(m) for k, m in scores.items()}
    comparisons = [(k, "sft420") for k in JOBS] + [
        ("expert_kl", "expert"), ("dk_kl", "dk"), ("dk_kl", "expert_kl"), ("dk", "expert")]
    diffs = {a + "-" + b: pair(scores[a][:,0], scores[b][:,0], questions) for a,b in comparisons}
    contrasts = {k:scores[k+"_kl"][:,0]-scores[k][:,0] for k in ("expert", "dk")}
    diffs["interaction"] = pair(contrasts["dk"], contrasts["expert"], questions)
    aligned = []
    for i, x in enumerate(initial):
        aligned.append(dict(id=x["id"], qid=questions[i], arms={
            k:dict(content=v[i]["content"], tokens=len(v[i]["tokens"]),
                   mean4=scores[k][i,0], scores=scores[k][i,1:].tolist()) for k,v in outcomes.items()}))
    report = dict(source=parent, config=CFG, receipts=receipts, means=means, pairs=diffs,
                  probe=joint_review(), calls=0, replayed=676, archived=24,
                  new_updates=0, clusters=len(set(questions)), seed=42, resamples=20000)
    lines(dest / "paired.jsonl", aligned)
    dump(dest / "summary.json", report)
    print({k:v["mean"]["mean4"] for k,v in means.items()})
    print(diffs)
    print(report["probe"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    tag = parser.parse_args().tag
    assert tag.isalnum()
    dest = ROOT / "baseline128_20261222_r1" / tag
    dest.mkdir(parents=True)
    import contextlib
    import traceback
    with (dest / "run.log").open("x", encoding="utf8") as log, contextlib.redirect_stdout(log):
        try:
            main(dest)
        except Exception:
            traceback.print_exc(file=log)
            raise
