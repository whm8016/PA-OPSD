"""Local E preparation and verification. No network or GPU access."""

import argparse, json, sys, re, shutil, traceback
from collections import Counter
from datetime import datetime
from . import (
    R,
    SRC,
    GPU,
    IDS,
    BASE,
    BUNDLE,
    PIN,
    PINS,
    sha,
    lines,
    dump,
    read,
    rows,
    digest,
)
from .lesson import ARMS, material, sources, panel, LESSON, PLACEBO


def frozen():
    return {
        "gpu.py": SRC / "gpu.py",
        "runner.py": GPU,
        "probe.py": SRC / "probe.py",
        "code.zip": BUNDLE / "code.zip",
        "base_verification.json": PIN,
    }


def contract():
    return {k: sha(p) for k, p in frozen().items()} | {
        "lesson.py": sha(SRC / "lesson.py"),
        "paths.py": sha(SRC / "__init__.py"),
    }


def snapshot(job, names):
    path = job / "source"
    path.mkdir()
    for name in names:
        src = SRC / name
        if src.suffix == ".py":
            compile(src.read_text("utf8"), name, "exec")
        shutil.copyfile(src, path / name)
    return {p.name: sha(p) for p in path.iterdir()}


def smoke_gate(smoke):
    if smoke:
        return None
    for f in sorted(R.glob("*/verified.json"), reverse=True):
        v = read(f)
        if (
            v.get("stage") == "probe"
            and v.get("ok")
            and v["smoke"]
            and v["code"] == contract()
            and v["n"] == 4
            and v["steps"] == 0
        ):
            assert sha(f.parent / "payload/bind.json") == v["bind"]
            return dict(tag=f.parent.name, verified=sha(f))
    raise ValueError("Need verified actual smoke with identical code.")


def prepare(job, smoke):
    gate = smoke_gate(smoke)
    data = material()
    pool = sources(data)
    cases, fit, tasks = panel(data, pool)
    lines(job / "evidence.jsonl", pool)
    lines(job / "cases.jsonl", cases)
    n = 4 if smoke else len(data)
    spec = dict(
        ids=IDS,
        population=128,
        questions=57,
        clusters=53,
        arms=ARMS,
        activated=sum(k["active"] for k in cases),
        lesson=LESSON,
        generic=PLACEBO,
        planned_items=sum(len(x["items"]) for x in tasks[:n]),
        n=n,
        smoke=smoke,
        steps=0,
        seed=42,
        api=0,
        student=BASE,
        dev_read=False,
        witness_counts=dict(Counter(len(x["sources"]) for x in cases)),
        primary="Mean over dual-outcome students of the within-student average of signed full-vocab margins separately in each status. Lesson minus length-matched generic. Positive favors lesson.",
        secondary="Person-equal raw probabilities, conditional logit gap, neutral and other mass. Full panel retained. Bootstrap clusters x5000, seed 42.",
        evidence=sha(job / "evidence.jsonl"),
        cases=sha(job / "cases.jsonl"),
        prereq=gate,
        inputs={p.as_posix(): h for p, h in PINS.items()},
        snapshot=snapshot(
            job,
            (
                "__main__.py",
                "__init__.py",
                "lesson.py",
                "probe.py",
                "gpu.py",
                "audit.py",
            ),
        ),
    )
    dump(job / "inputs.json", spec)
    p = job / "payload"
    p.mkdir()
    for name, path in frozen().items():
        shutil.copyfile(path, p / name)
    lines(p / "fit.jsonl", fit)
    lines(p / "trajectories.jsonl", tasks)
    cfg = dict(
        tag=job.name,
        stage="probe",
        study="probe",
        arm="paired",
        smoke=smoke,
        parent=BASE,
        student="sft420",
        student_sha=BASE,
        revision=read(PIN)["base_revision"],
        seed=42,
        n=n,
        steps=0,
        code=contract(),
        plan=sha(job / "inputs.json"),
        sha={f.name: sha(f) for f in p.iterdir()},
    )
    dump(p / "bind.json", cfg)
    dump(
        job / "prepared.json",
        dict(
            bind=sha(p / "bind.json"),
            cfg=cfg,
            api=0,
            timestamp=datetime.now().isoformat(),
        ),
    )
    print(
        "prepared",
        job.name,
        n,
        spec["planned_items"],
        spec["witness_counts"],
        flush=True,
    )


def check_payload(job, cfg):
    # The transport adds one wrapper after the prepared manifest is sealed.
    import tarfile
    p = job / "payload"
    assert cfg["sha"] == {f.name: sha(f) for f in p.iterdir()
                          if f.name not in {"bind.json", "launch.sh"}}
    if (job / "launched.json").exists() or (p / "launch.sh").exists():
        launch = read(job / "launched.json")
        assert sha(job / "send.tgz") == launch["sha"]
        assert launch["command"] in (p / "launch.sh").read_text("utf8")
        with tarfile.open(job / "send.tgz") as t:
            assert sorted(t.getnames()) == sorted(f.name for f in p.iterdir())
            for member in t.getmembers():
                assert member.isfile()
                assert t.extractfile(member).read() == (p / member.name).read_bytes()


def verify(job):
    from .audit import evaluate, write

    p = job / "payload"
    cfg = read(p / "bind.json")
    v = read(job / "prepared.json")
    assert cfg == v["cfg"] and cfg["tag"] == job.name and cfg["code"] == contract()
    assert sha(p / "bind.json") == v["bind"] and cfg["plan"] == sha(job / "inputs.json")
    spec = read(job / "inputs.json")
    assert spec["snapshot"] == {f.name: sha(f) for f in (job / "source").iterdir()}
    assert sha(SRC / "audit.py") == spec["snapshot"]["audit.py"]
    check_payload(job, cfg)
    ret = read(job / "returned.json")
    assert ret["exit"] == 0 and sha(job / "return.tar") == ret["archive"]
    out = job / "result"
    assert ret["files"] and all(
        sha(job / name) == h for name, h in ret["files"].items()
    )
    assert all(
        f.relative_to(job).as_posix() in ret["files"]
        for f in out.rglob("*")
        if f.is_file()
    )
    assert {f.name for f in out.iterdir()} == {"done.json", "forward.jsonl"}
    done = read(out / "done.json")
    assert all(
        done[k] == cfg[k] for k in ("n", "smoke", "stage", "arm", "steps", "seed")
    )
    assert done["teacher"] == done["student"] == BASE and done["bind"] == v["bind"]
    assert (
        done["files"] == 9
        and done["verified_base"] == cfg["revision"]
        and done["steps"] == 0
    )
    assert done["params"] == 392 and done["api"] == 0 and not done["norms"]
    data = material()
    pool = sources(data)
    cases, fit, tasks = panel(data, pool)
    assert cases == rows(job / "cases.jsonl") and pool == rows(job / "evidence.jsonl")
    assert (
        sha(job / "cases.jsonl") == spec["cases"]
        and sha(job / "evidence.jsonl") == spec["evidence"]
    )
    assert fit == rows(p / "fit.jsonl") and tasks == rows(p / "trajectories.jsonl")
    assert cfg["n"] == (4 if cfg["smoke"] else 128)
    n = cfg["n"]
    records = rows(out / "forward.jsonl")
    assert len(records) == spec["planned_items"]
    report, individual, detail = evaluate(cases[:n], tasks[:n], records)
    write(job, report, individual, detail)
    receipt = dict(
        tag=job.name,
        ok=True,
        stage="probe",
        arm="paired",
        smoke=cfg["smoke"],
        bind=v["bind"],
        n=n,
        items=len(records),
        steps=0,
        api=0,
        code=cfg["code"],
        seconds=done["seconds"],
        go_fit=False,
        report=digest(report),
        files={
            k: sha(job / k)
            for k in ("audit.json", "people.jsonl", "items.jsonl", "结果.md")
        },
    )
    target = job / "verified.json"
    if not target.exists():
        dump(target, receipt)
    assert read(target) == receipt
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    assert __debug__
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("tag")
    prep.add_argument("stage", choices=["probe"])
    prep.add_argument("size", choices=["smoke", "full"])
    sub.add_parser("verify").add_argument("tag")
    sub.add_parser("offline").add_argument("tag")
    a = cli.parse_args()
    assert re.fullmatch(r"[a-z0-9_]{1,55}", a.tag)
    job = R / a.tag
    if a.action != "verify":
        job.mkdir(parents=True, exist_ok=False)
    assert job.is_dir()
    log = job / (
        "local_" + a.action + "_" + datetime.now().strftime("%H%M%S_%f") + ".json"
    )
    try:
        if a.action == "prepare":
            prepare(job, a.size == "smoke")
        elif a.action == "verify":
            verify(job)
        else:
            from .offline import run

            run(job, snapshot)
    except Exception:
        dump(log, dict(ok=False, command=sys.argv, error=traceback.format_exc()))
        raise
    dump(log, dict(ok=True, command=sys.argv))


if __name__ == "__main__":
    main()
