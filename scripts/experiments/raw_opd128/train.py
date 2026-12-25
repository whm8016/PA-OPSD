"""Package original CE targets with the reviewed V4 teacher messages."""
from ..v4_opsd128 import train as original
from . import train_learn as learner
from .train_learn import _read as read, _rows as rows, _sha as sha, PARENT as PIN
from .divergence import MODES, TAU
from pathlib import Path
import json
import shutil

B, dump = original.B, original.dump
SRC = Path(__file__).parent
RAW = B/"raw_v4_420_20261223_r1/pack02/init"
OLD = B/"v4_opsd128_20261224_r1"
NOTES = OLD/"materials03"


def _driver(d):
    original._driver(d)
    shutil.copyfile(SRC/"train_learn.py", d/"learn.py")
    shutil.copyfile(SRC/"divergence.py", d/"divergence.py")
    for p in d.glob("*.py"):
        compile(p.read_bytes(), str(p), "exec")


def _inputs(materials, arm, short):
    assert arm in MODES and materials.resolve() == NOTES.resolve()
    assert sha(NOTES/"fit.jsonl") == "7b9832c614dca37e52519b914865974754be16ca27dcfaeed5fa2def832ddea2"
    assert sha(RAW/"sft420.jsonl") == "fca35441e4a8044b783fef108d79fd5aac75a7ba27503bd0c51962707dea70a0"
    assert sha(RAW/"tokens.jsonl") == "73dfc0f5d6c5312211a6b621e75c3bc1689676dda11a3a0a94d6a5ed0fd2c83d"
    base, dev = original._inputs(NOTES, "E" if arm in ("R", "H") else arm, False)
    raw = {x["id"]:x for x in rows(RAW/"sft420.jsonl")}
    tok = {x["id"]:x["target"] for x in rows(RAW/"tokens.jsonl")}
    assert len(raw) == 420 and len(tok) == 560 and rows(RAW/"dev.jsonl") == dev
    fit = []
    for x in base:
        k = x["id"]
        assert all(raw[k][a] == x[a] for a in ("public","prediction","id"))
        teachers = {arm: x["teachers"]["E" if arm in ("R","H") else arm]} if arm != "A" else {}
        fit.append(dict(raw[k], full=tok[k], teachers=teachers))
        learner.teacher(fit[-1], arm)
    return (fit[:4], dev[:4]) if short else (fit, dev)


def package(stage, arm, short, uuid, materials):
    materials = Path(materials)
    fit, dev = _inputs(materials, arm, short)
    d = Path(stage)/"payload"
    d.mkdir(parents=True)
    _driver(d)
    for name, data in (("fit", fit), ("dev", dev)):
        with (d/(name+".jsonl")).open("x", encoding="utf8", newline="\n") as f:
            for x in data:
                print(json.dumps(x, ensure_ascii=False, allow_nan=False), file=f)
    cfg = dict(arm=arm, short=short, parent=PIN, uuid=uuid, budget=learner.BUDGET,
               seed=42, lr=5e-5, batch=4, sampler=learner.SAMPLER[arm], kl_position="uniform",
               objective=MODES[arm], threshold=TAU, ce_source="raw_v4_420", raw=sha(RAW/"sft420.jsonl"),
               materials=materials.resolve().relative_to(B.resolve()).as_posix(),
               plan=sha(materials/"manifest.json"), fit=sha(materials/"fit.jsonl"),
               sha={p.name:sha(p) for p in sorted(d.iterdir())})
    dump(d/"bind.json", cfg)
    return d


def verify(job):
    job = Path(job)
    d = job/"payload"
    cfg = read(d/"bind.json")
    materials = B/cfg["materials"]
    assert cfg["raw"] == sha(RAW/"sft420.jsonl") and cfg["objective"] == MODES[cfg["arm"]]
    assert cfg["threshold"] == TAU and cfg["kl_position"] == "uniform" and cfg["ce_source"] == "raw_v4_420"
    assert sha(materials/"manifest.json") == cfg["plan"] and sha(materials/"fit.jsonl") == cfg["fit"]
    fit, dev = _inputs(materials, cfg["arm"], cfg["short"])
    assert rows(d/"fit.jsonl") == fit and rows(d/"dev.jsonl") == dev
    c = learner.verify(job)
    assert c["eos"] + c["truncated"] == len(dev)
    c["teacher_public"] = sum(learner.teacher(x, cfg["arm"]) == x["public"] for x in fit)
    c["training_truncated"] = sum(bool(z["tokens"]) and z["tokens"][-1] not in
                                  read(job/"result/initial.json")["stops"]
                                  for z in rows(job/"result/rollouts.jsonl"))
    dump(job/"verified.json", c)
    return c
