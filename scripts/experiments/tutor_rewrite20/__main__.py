"""Local W preflight and receipt checks. No API, SSH, or GPU commands."""

import math, argparse, sys, shutil, traceback, re, json
from datetime import datetime
from zipfile import ZipFile
from . import R, SRC, PINS, BASE, BUNDLE, PIN, sha, rows, read, dump, lines
from .panel import bind, ARMS
from ..tutor_evolve20.lesson import engine

FILES = (
    "__init__.py",
    "__main__.py",
    "panel.py",
    "blind.py",
    "gpu.py",
    "PLAN.md",
)


def fingerprint():
    return {f: sha(SRC / f) for f in FILES}


def smoke_source(smoke):
    if smoke:
        return None
    for fp in sorted(R.glob("*/verified.json"), reverse=True):
        ok = read(fp)
        if (
            ok["ok"]
            and ok["smoke"]
            and ok["code"] == fingerprint()
            and ok["n"] == 12
            and ok["controls"] == 3
            and ok["stage"] == "probe"
        ):
            assert sha(fp.parent / "result/rewrites.jsonl") == ok["raw"]
            return dict(tag=fp.parent.name, receipt=sha(fp), raw=ok["raw"])
    raise RuntimeError("An identical, verified 12-person generation smoke is required.")


def materials(job, phase):
    cases, jobs = bind()
    src = job / "source"
    src.mkdir()
    for name in FILES:
        if name.endswith(".py"):
            compile((SRC / name).read_text("utf8"), name, "exec")
        shutil.copyfile(SRC / name, src / name)
    lines(job / "cases.jsonl", cases)
    lines(
        job / "manifest.jsonl",
        [
            {
                k: x[k]
                for k in (
                    "i",
                    "id",
                    "original_i",
                    "qid",
                    "cluster",
                    "cut",
                    "remaining",
                    "own",
                    "dk",
                    "exposed",
                    "partial",
                    "clean",
                    "other",
                )
            }
            for x in cases
        ],
    )
    dump(
        job / "plan.json",
        dict(
            tag=job.name,
            mode=phase,
            n=37,
            population=128,
            api=0,
            steps=0,
            code=fingerprint(),
            inputs={p.as_posix(): v for p, v in PINS.items()},
            hashes={p.name: sha(p) for p in job.iterdir() if p.is_file()},
            primary="strict repair vs generic, all 37 fixed errors, single masked reviewer",
            spec=sha(SRC / "PLAN.md"),
        ),
    )
    return cases, jobs


def prepare(job, smoke):
    gate = smoke_source(smoke)
    cases, jobs = materials(job, "smoke" if smoke else "full")
    n = 12 if smoke else 37
    p = job / "payload"
    p.mkdir()
    lines(p / "jobs.jsonl", jobs[:n])
    for src, name in (
        (BUNDLE / "code.zip", "code.zip"),
        (PIN, "base_verification.json"),
        (SRC / "gpu.py", "gpu.py"),
    ):
        shutil.copyfile(src, p / name)
    with ZipFile(p / "code.zip") as z:
        assert all(
            (
                x.startswith("scripts/")
                or x in {"data_collator.py", "opsd_trainer.py", "pa_opsd_collator.py"}
            )
            and ".." not in x
            and x.endswith(".py")
            for x in z.namelist()
        )
        assert "scripts/experiments/action_distillation/provenance.py" in z.namelist()
    cfg = dict(
        tag=job.name,
        stage="probe",
        arm="paired",
        study="probe",
        arms=list(ARMS),
        steps=0,
        smoke=smoke,
        seed=42,
        n=n,
        batch=12,
        limit=192,
        revision=read(PIN)["base_revision"],
        parent=BASE,
        student_sha=BASE,
        code=fingerprint(),
        prereq=gate,
        plan=sha(job / "plan.json"),
        sha={f.name: sha(f) for f in p.iterdir()},
    )
    dump(p / "bind.json", cfg)
    dump(
        job / "prepared.json",
        dict(
            cfg=cfg, bind=sha(p / "bind.json"), api=0, time=datetime.now().isoformat()
        ),
    )
    print(
        "ready",
        job.name,
        n,
        "prompts",
        n * 5,
        "fallback",
        sum(not x[a] for x in cases[:n] for a in ("own", "dk")),
        flush=True,
    )


def validate(cases, jobs, results, stops):
    assert len(cases) == len(jobs) == len(results) in (12, 37)
    assert 151645 in stops and all(type(t) == int for t in stops)
    checked = 0
    for x, j, r in zip(cases, jobs, results, strict=True):
        assert r["i"] == j["i"] == x["i"] and r["id"] == j["id"] == x["id"]
        assert r["batch"] == j["batch"] and r["width"] == j["width"]
        assert j["prefix"] == x["old_tokens"][: x["cut"]]
        assert tuple(r["outputs"]) == ARMS
        for arm, y in r["outputs"].items():
            assert set(y) == {
                "prompt",
                "tokens",
                "content",
                "teacher",
                "student",
                "delta",
                "first_t",
                "first_s",
            }
            assert j["prompts"][arm] + j["prefix"] == y["prompt"]
            assert (
                y["first_t"] == len(y["prompt"]) - 1
                and y["first_s"] == len(j["prompts"]["public"]) + x["cut"] - 1
            )
            v = y["tokens"]
            assert 0 < len(v) <= x["remaining"] == 192 - x["cut"] and all(
                type(t) == int and 0 <= t < 152064 for t in v
            )
            assert all(t not in stops for t in v[:-1]) and (
                v[-1] in stops or len(v) == x["remaining"]
            )
            assert engine().decode(v, skip_special_tokens=True) == y["content"]
            assert (
                engine().decode(j["prefix"] + v, skip_special_tokens=True)
                == x["retained"] + y["content"]
            )
            for _, t, s, d in zip(
                v, y["teacher"], y["student"], y["delta"], strict=True
            ):
                assert (
                    math.isfinite(t)
                    and math.isfinite(s)
                    and max(t, s) <= 0
                    and d == t - s
                )
                if arm == "public":
                    assert d == 0
            if arm in ("dk", "own") and not x[arm]:
                assert y == r["outputs"]["generic"], (
                    "mismatched fallback",
                    x["i"],
                    arm,
                )
                checked += 1
    assert checked == (3 if len(cases) == 12 else 9)
    return checked


def save_once(path, content):
    if path.suffix == ".md":
        if not path.exists():
            with path.open("x", encoding="utf8") as f:
                f.write(content)
        assert path.read_text("utf8") == content
    else:
        write, load = (lines, rows) if path.suffix == ".jsonl" else (dump, read)
        if not path.exists():
            write(path, content)
        assert load(path) == content


def validate_transport(job, cfg):
    from ..tutor_evolve20.__main__ import check_payload

    # The approved transport adds launch.sh after bind.json has been frozen.
    assert (job / "launched.json").is_file() and (job / "send.tgz").is_file()
    assert (job / "payload/launch.sh").is_file()
    check_payload(job, cfg)


def verify(job):
    from .blind import conceal

    p = job / "payload"
    cfg = read(p / "bind.json")
    initial = read(job / "prepared.json")
    assert (
        initial["bind"] == sha(p / "bind.json")
        and cfg == initial["cfg"]
        and cfg["tag"] == job.name
    )
    assert (
        cfg["parent"] == cfg["student_sha"] == BASE
        and cfg["code"] == fingerprint()
        and cfg["arms"] == list(ARMS)
    )
    validate_transport(job, cfg)
    assert cfg["plan"] == sha(job / "plan.json")
    spec = read(job / "plan.json")
    assert (
        spec["code"]
        == cfg["code"]
        == {f.name: sha(f) for f in (job / "source").iterdir()}
    )
    assert spec["inputs"] == {p.as_posix(): h for p, h in PINS.items()}
    assert all(sha(job / k) == h for k, h in spec["hashes"].items())
    ret = read(job / "returned.json")
    assert (
        ret["exit"] == 0 and ret["archive"] == sha(job / "return.tar") and ret["files"]
    )
    assert all(sha(job / name) == h for name, h in ret["files"].items())
    out = job / "result"
    assert {v.name for v in out.iterdir()} == {"rewrites.jsonl", "done.json"}
    assert all(f.relative_to(job).as_posix() in ret["files"] for f in out.iterdir())
    done = read(out / "done.json")
    assert done["api"] == done["steps"] == 0 and done["params"] == 392
    assert (
        done["deterministic"]
        and done["warm"] == BASE
        and done["base"] == cfg["revision"]
        and done["files"] == 9
    )
    assert done["bind"] == initial["bind"]
    assert all(
        cfg[k] == done[k] for k in ("stage", "smoke", "arms", "n", "seed", "steps")
    )
    n = cfg["n"]
    assert n == (12 if cfg["smoke"] else 37)
    assert done["batches"] == ([12] if cfg["smoke"] else [12] * 3 + [1])
    assert done["responses"] == 5 * n
    cases, jobs = bind()
    assert cases == rows(job / "cases.jsonl") and jobs[:n] == rows(p / "jobs.jsonl")
    results = rows(out / "rewrites.jsonl")
    controls = validate(cases[:n], jobs[:n], results, done["stops"])
    assert controls == done["controls"] == done["repeats"]
    if not cfg["smoke"]:
        gate = cfg["prereq"]
        s = R / gate["tag"]
        assert (
            sha(s / "verified.json") == gate["receipt"]
            and sha(s / "result/rewrites.jsonl") == gate["raw"]
        )
        earlier = rows(s / "result/rewrites.jsonl")
        assert len(earlier) == 12 and earlier == results[:12], (
            "SFT reload first-batch replay changed"
        )
    blind = conceal(job, cases, results, done["stops"]) if not cfg["smoke"] else None
    receipt = dict(
        tag=job.name,
        ok=True,
        smoke=cfg["smoke"],
        n=n,
        steps=0,
        api=0,
        stage="probe",
        arm="paired",
        code=fingerprint(),
        controls=controls,
        reload_people=0 if cfg["smoke"] else 12,
        go_fit=False,
        seconds=done["seconds"],
        raw=sha(out / "rewrites.jsonl"),
        bind=initial["bind"],
        cases=sha(job / "cases.jsonl"),
        done=sha(out / "done.json"),
        blind=blind,
    )
    save_once(job / "verified.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    assert __debug__
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("tag")
    prep.add_argument("stage", choices=["probe"])
    prep.add_argument("size", choices=["smoke", "full"])
    sub.add_parser("verify").add_argument("tag")

    args = cli.parse_args()
    assert re.fullmatch(r"[a-z0-9_]{1,64}", args.tag)
    job = R / args.tag
    if args.mode != "verify":
        job.mkdir(parents=True, exist_ok=False)
    assert job.is_dir()
    log = job / (
        "local_" + datetime.now().strftime("%H%M%S_%f") + "_" + args.mode + ".json"
    )
    try:
        if args.mode == "prepare":
            prepare(job, args.size == "smoke")
        else:
            verify(job)
    except Exception:
        dump(log, dict(ok=False, command=sys.argv, error=traceback.format_exc()))
        raise
    dump(log, dict(ok=True, command=sys.argv))


if __name__ == "__main__":
    main()
