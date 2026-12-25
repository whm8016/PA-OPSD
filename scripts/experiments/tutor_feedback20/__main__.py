"""Local preparation and verification only. No network, GPU, or scoring API calls."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import traceback
from datetime import datetime

from . import ADAPTER, BASE, BUNDLE, JOINT, PIN, R, SRC, dump, read, sha
from .core import digest
from .panel import prepare_panel


def sources(stage):
    paths = {name: SRC / name for name in ("gpu.py", "core.py", "probe.py")}
    if stage == "matched":
        paths.update(
            {
                "frozen.py": SRC / "probe.py",
                "probe.py": SRC / "matched.py",
                "qualify.py": SRC / "qualify.py",
            }
        )
    if stage == "fit":
        paths.update(
            {
                "runner.py": SRC / "gpu.py",
                "gpu.py": SRC / "train_entry.py",
                "online.py": SRC / "online.py",
                "b0.py": SRC.parent / "tutor_loss20/learn.py",
                "original.py": BUNDLE / "learn.py",
            }
        )
        assert (
            sha(paths["original.py"])
            == "1d0bd6e3d1503f10642f2431e05ea87a0b1f11e40fd73b06605d39486f643377"
        )
        assert "torch.use_deterministic_algorithms(True)" in paths["b0.py"].read_text(
            "utf8"
        )
    return paths


def fingerprint(stage):
    return {name: sha(f) for name, f in sources(stage).items()}


def gate(stage, smoke, arm, student):
    # Audit-only folders may contain a signed report without a model stage.
    completed = []
    for p in R.glob("*/verified.json"):
        receipt = read(p)
        if receipt.get("stage") not in {"probe", "matched", "fit"}:
            continue
        assert receipt["tag"] == p.parent.name
        completed.append(receipt)
    probes = [
        x
        for x in completed
        if x["ok"] and x["stage"] == "probe" and x["code"] == fingerprint("probe")
    ]
    receipts = {}
    if stage == "fit":
        passes = [x for x in probes if not x["smoke"] and x["go_fit"]]
        assert passes, (
            "A verified full paired probe with positive direction is required."
        )
        receipts["probe"] = passes[-1]["tag"]
    if not smoke:
        matches = [
            x
            for x in completed
            if x["ok"]
            and x["stage"] == stage
            and x["smoke"]
            and x["student"] == student
            and x["arm"] == arm
            and x["code"] == fingerprint(stage)
        ]
        assert matches, "Missing verified, matching real smoke test."
        receipts["smoke"] = matches[-1]["tag"]
    return receipts


def prepare(args, job):
    smoke = args.size == "smoke"
    arm = {"probe": "paired", "matched": "matched"}.get(args.stage, args.arm)
    if args.stage in ("probe", "matched"):
        assert args.student == "sft420" and args.arm == "live"
    receipts = gate(args.stage, smoke, arm, args.student)
    p = job / "payload"
    p.mkdir()
    audit = prepare_panel(job, args.stage, smoke)
    code = fingerprint(args.stage)
    for name, path in sources(args.stage).items():
        compile(path.read_text("utf8"), name, "exec")
        shutil.copyfile(path, p / name)
    shutil.copyfile(BUNDLE / "code.zip", p / "code.zip")
    shutil.copyfile(PIN, p / "base_verification.json")
    if args.student == "joint42":
        assert sha(ADAPTER / "adapter_model.safetensors") == JOINT
        assert (
            sha(ADAPTER / "adapter_config.json")
            == "16bbc533a256daa7ad47adf1afbb47a448d98f6ad16521edfb9a9a546d1fdb28"
        )
        shutil.copyfile(
            ADAPTER / "adapter_model.safetensors", p / "student.safetensors"
        )
    cfg = dict(
        tag=args.tag,
        stage="probe" if args.stage == "matched" else args.stage,
        study=args.stage,
        smoke=smoke,
        arm=arm,
        parent=BASE,
        student=args.student,
        student_sha=BASE if args.student == "sft420" else JOINT,
        revision=read(PIN)["base_revision"],
        method="forward3" if args.stage == "fit" else "paired",
        seed=42,
        lr=5e-5,
        batch=4,
        limit=192,
        steps=0 if args.stage in ("probe", "matched") else audit["active"] // 4,
        n=audit["active"],
        code=code,
        plan=sha(job / "inputs.json"),
        prereq=receipts,
        trajectory_source={"probe": "joint01", "matched": "draft01", "fit": "current"}[
            args.stage
        ],
        sha={f.name: sha(f) for f in p.iterdir()},
    )
    assert all(cfg["sha"][k] == h for k, h in code.items())
    dump(p / "bind.json", cfg)
    dump(
        job / "prepared.json",
        dict(
            bind=sha(p / "bind.json"),
            cases=sha(job / "cases.jsonl"),
            dev=sha(job / "dev_manifest.jsonl"),
            cfg=cfg,
            api=0,
            timestamp=datetime.now().isoformat(),
            gate="eligible>=12, paired mean P(allowed branch) increases, wins>losses, "
            "paired mean P(complete successful ID) does not decrease",
            primary="live minus baseline at actual first unsupported branch",
        ),
    )
    print(
        args.tag,
        args.stage,
        arm,
        "smoke" if smoke else "full",
        cfg["n"],
        audit["eligible"],
        flush=True,
    )


def verify(job):
    p = job / "payload"
    cfg = read(p / "bind.json")
    link = read(job / "prepared.json")
    assert cfg == link["cfg"] and cfg["tag"] == job.name
    assert sha(p / "bind.json") == link["bind"]
    assert link["cases"] == sha(job / "cases.jsonl") and link["dev"] == sha(
        job / "dev_manifest.jsonl"
    )
    study = cfg.get("study", cfg["stage"])
    assert cfg["plan"] == sha(job / "inputs.json") and cfg["code"] == fingerprint(study)
    assert all(sha(p / k) == h for k, h in cfg["sha"].items())
    ret = read(job / "returned.json")
    assert ret["exit"] == 0 and ret["files"]
    assert all(sha(job / k) == h for k, h in ret["files"].items())
    out = job / "result"
    assert all(
        f.relative_to(job).as_posix() in ret["files"]
        for f in out.rglob("*")
        if f.is_file()
    )
    done = read(out / "done.json")
    for k in ("n", "stage", "seed", "steps", "arm", "smoke"):
        assert done[k] == cfg[k], k
    assert done["teacher"] == BASE and done["student"] == cfg["student_sha"]
    assert done["params"] == 392 and done["api"] == 0 and done["bind"] == link["bind"]
    assert done["verified_base"] == cfg["revision"] and done["files"] == 9
    if cfg["stage"] == "probe":
        from .audit import probe_check

        assert not done["norms"] and not (out / "adapter").exists()
        report, go = probe_check(job, cfg)
        if study == "matched":
            from .matched_check import matched_check

            report, go = matched_check(job, cfg, report), False
    else:
        from .fit_check import fit_check

        report, go = fit_check(job, cfg, done), False
    receipt = dict(
        ok=True,
        stage=study,
        arm=cfg["arm"],
        smoke=cfg["smoke"],
        n=cfg["n"],
        steps=done["steps"],
        student=cfg["student"],
        code=cfg["code"],
        tag=job.name,
        go_fit=go,
        outputs=ret["archive"],
        report=digest(report),
        seconds=done["seconds"],
        api=0,
    )
    for name, value in (("audit.json", report), ("verified.json", receipt)):
        target = job / name
        if not target.exists():
            dump(target, value)
        assert read(target) == json.loads(json.dumps(value))
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("tag")
    prep.add_argument("stage", choices=("probe", "matched", "fit"))
    prep.add_argument("size", choices=("smoke", "full"))
    prep.add_argument(
        "--arm",
        choices=("live", "baseline", "self", "always", "checked", "generic"),
        default="live",
    )
    prep.add_argument("--student", choices=("sft420", "joint42"), default="sft420")
    sub.add_parser("verify").add_argument("tag")
    args = parser.parse_args()
    assert re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.tag)
    job = R / args.tag
    if args.action == "prepare":
        job.mkdir(parents=True, exist_ok=False)
    assert job.is_dir()
    log = job / (
        "local_" + datetime.now().strftime("%H%M%S_%f") + "_" + args.action + ".json"
    )
    try:
        if args.action == "prepare":
            prepare(args, job)
        else:
            verify(job)
    except Exception:
        dump(log, dict(ok=False, command=sys.argv, error=traceback.format_exc()))
        raise
    dump(log, dict(ok=True, command=sys.argv))


if __name__ == "__main__":
    main()
