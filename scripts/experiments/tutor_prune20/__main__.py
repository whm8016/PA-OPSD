"""Local package and acceptance only. Remote entry equals the archived D probe."""

import argparse
import ast
import re
import shutil
import traceback

from ..tutor_harness20.__main__ import log
from . import ARMS, CONTRASTS, PINS, PRIMARY, PROBE, ROOT, SRC, d
from .design import build, payload


def stage(name):
    if not re.fullmatch("[a-zA-Z][a-zA-Z_0-9]{0,58}", name):
        raise ValueError("Use a new alphanumeric stage")
    return ROOT / name


def plan(smoke, panel):
    return {
        "kind": "probe",
        "treatment": "prune",
        "seed": 42,
        "parent": d.BASE,
        "smoke": smoke,
        "deterministic": True,
        "workspace": ":4096:8",
        "upstream": "ba40af3b9e976f5960c42a15a645c0e9c3a7d718",
        "fit_ids": [x["id"] for x in panel],
        "dev_ids": [],
        "probe_people": 4 if smoke else 128,
        "train_people": 0,
        "eval_people": 0,
        "opt_steps": 0,
        "api_calls": 0,
        "uses_sealed": False,
        "sources": {p.as_posix(): h for p, h in PINS.items()},
        "code": {p.name: d.sha(p) for p in sorted(SRC.glob("*.py"))},
        "conditions": list(ARMS),
        "contrasts": [list(c) for c in CONTRASTS],
        "primary": list(PRIMARY),
        "endpoint": "First bracketed id, actual prefix through the first invalid digit inclusive. "
        "Mean probability of allowed next digits, average within person, then equal questions. "
        "No id or no success contributes zero difference. All 128. Separate person mean. "
        "95% percentile bootstrap on 53 stem clusters, 5000, seed42.",
        "secondary": "Actual first-off digit, natural math marker and controlled math branch are separate. "
        "Report all, matched, matched with absolute token gap <=16, relative time and related errors. "
        "W minus joint and select minus W add to select minus joint on every person. "
        "No attribution to student generation, final ID accuracy or training.",
        "matching": "min(card successes,card errors) on each side. Minimize token gap in whole prompt, "
        "then sum of chronological gaps, then position gap then original order. No draft uses.",
    }


def receipt_ok(job, bind):
    f = job / "verified.json"
    p = job / "payload"
    if not f.is_file() or not (p / "bind.json").is_file():
        return False
    m = d.read(f)
    if not (
        isinstance(m, dict)
        and m.get("passed") is True
        and m.get("smoke") is True
        and m.get("kind") == "probe"
        and m.get("treatment") == "prune"
        and m.get("n") == 4
        and m.get("bind") == d.sha(p / "bind.json")
    ):
        return False
    prior = d.read(p / "bind.json")
    return (
        prior.get("sha") == bind["sha"]
        and prior.get("smoke") is True
        and prior.get("arms") == list(ARMS)
        and prior.get("parent") == d.BASE
        and all(
            (p / k).is_file() and d.sha(p / k) == v for k, v in prior["sha"].items()
        )
        and (job / "result/scores.jsonl").is_file()
        and d.sha(job / "result/scores.jsonl") == m.get("sha")
    )


def prepare(job, smoke):
    assert __debug__
    job.mkdir(parents=True, exist_ok=False)
    log(job, "preparing", smoke=smoke)
    local = job / "source"
    local.mkdir()
    for f in sorted(SRC.iterdir()):
        if f.suffix in {".py", ".md"}:
            shutil.copyfile(f, local / f.name)
            if f.suffix == ".py":
                ast.parse(f.read_text("utf8"))
    panel, stats = build()
    cfg = plan(smoke, panel)
    d.dump(job / "preflight.json", stats)
    d.lines(job / "panel.jsonl", panel)
    d.dump(job / "plan.json", cfg)
    p = job / "payload"
    p.mkdir()
    shutil.copyfile(d.J / "payload/code.zip", p / "code.zip")
    shutil.copyfile(PROBE / "payload/gpu.py", p / "gpu.py")
    ast.parse((p / "gpu.py").read_text("utf8"))
    d.lines(p / "probe.jsonl", payload(panel))
    bind = {
        "arm": "probe",
        "kind": "probe",
        "parent": d.BASE,
        "treatment": "prune",
        "smoke": smoke,
        "plan": d.sha(job / "plan.json"),
        "arms": list(ARMS),
        "sha": {f.name: d.sha(f) for f in sorted(p.iterdir())},
    }
    if not smoke:
        ok = next(
            (
                v.parent
                for v in sorted(ROOT.glob("*/verified.json"), reverse=True)
                if receipt_ok(v.parent, bind)
            ),
            None,
        )
        if ok is None:
            raise RuntimeError("The same payload needs a verified smoke pass")
        bind.update(smoke_verified=ok.name)
    d.dump(p / "bind.json", bind)
    d.dump(
        job / "prepared.json",
        {
            "bind": d.sha(p / "bind.json"),
            "panel": d.sha(job / "panel.jsonl"),
            "plan": bind["plan"],
            "kind": "probe",
            "smoke": smoke,
            "treatment": "prune",
        },
    )
    log(job, "prepared", payload=str(p), smoke=smoke)
    print(p, stats, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True, dest="cmd")
    setup = sub.add_parser("prepare")
    setup.add_argument("stage")
    setup.add_argument("kind", choices=["probe"])
    setup.add_argument("mode", choices=["smoke", "full"])
    check = sub.add_parser("verify")
    check.add_argument("stage")
    a = parser.parse_args()
    job = stage(a.stage)
    if a.cmd == "prepare" and job.exists():
        raise FileExistsError(job)
    try:
        if a.cmd == "prepare":
            prepare(job, a.mode == "smoke")
        else:
            from .audit import verify

            report = verify(job)
            log(job, "verified", **report)
            print(report, flush=True)
    except BaseException:
        if job.is_dir():
            log(job, a.cmd + "_failed", trace=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
