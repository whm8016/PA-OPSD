"""Build and verify local packages. Remote transport belongs to the shared dispatcher."""

import argparse
import ast
import datetime as dt
import re
import shutil
import traceback

from . import (
    ARMS,
    BASE,
    DK,
    LOSS,
    PINS,
    ROOT,
    SRC,
    J,
    dump,
    lines,
    read,
    rows,
    sha,
    source_hash,
)
from .design import build


def stage(name):
    if not re.fullmatch("[a-zA-Z][A-Za-z0-9_]{0,58}", name):
        raise ValueError("Use a new, alphanumeric stage tag")
    return ROOT / name


def log(job, state, **fields):
    import json

    when = dt.datetime.now().astimezone().isoformat()
    with (job / "status.jsonl").open("a", encoding="utf8") as stream:
        print(
            json.dumps(dict(time=when, state=state, **fields), ensure_ascii=False),
            file=stream,
        )


def plan(kind, arm, smoke, panel, data, dev):
    n = 4 if smoke else len(panel)
    return {
        "kind": kind,
        "treatment": arm,
        "smoke": smoke,
        "seed": 42,
        "parent": BASE,
        "protocol": "zero-update replay of saved SFT greedy trajectories"
        if kind == "probe"
        else "online CE+FKL, deterministic B0 with joint01 loop, teacher-only intervention",
        "workspace": ":4096:8",
        "deterministic": True,
        "teacher": "matched420 snapshot",
        "upstream": "ba40af3b9e976f5960c42a15a645c0e9c3a7d718",
        "probe_people": n if kind == "probe" else 0,
        "train_people": n if kind == "fit" else 0,
        "eval_people": (4 if smoke else 140) if kind == "fit" else 0,
        "opt_steps": (n // 4 if kind == "fit" else 0),
        "batch": 4,
        "lr": (5e-5 if kind == "fit" else None),
        "fit_ids": [x["id"] for x in data],
        "dev_ids": [x["id"] for x in dev] if kind == "fit" else [],
        "uses_sealed": False,
        "api_calls": 0,
        "sources": {p.as_posix(): h for p, h in PINS.items()},
        "code": source_hash(),
        "conditions": list(ARMS) if kind == "probe" else [arm],
    }


def eligible_smoke(bind):
    for v in ROOT.glob("*/verified.json"):
        job = v.parent
        meta = read(v)
        if not (
            isinstance(meta, dict)
            and meta.get("smoke") is True
            and meta.get("passed") is True
            and meta.get("kind") == bind["kind"]
            and meta.get("treatment") == bind["treatment"]
            and meta.get("bind")
            and (job / "payload/bind.json").is_file()
        ):
            continue
        prev = read(job / "payload/bind.json")
        if not (
            prev.get("smoke") is True
            and prev.get("sha") == bind["sha"]
            and sha(job / "payload/bind.json") == meta["bind"]
        ):
            continue
        if all(sha(job / "payload" / k) == h for k, h in prev["sha"].items()):
            return v.parent.name
    return None


def reference_control(smoke):
    for v in sorted(
        LOSS.glob("b0_smoke*/verified.json" if smoke else "b0_fit*/verified.json"),
        reverse=True,
    ):
        b = read(v)
        if not (
            isinstance(b, dict)
            and b.get("deterministic") is True
            and b.get("passed") is True
            and b.get("key") == "b0"
            and b.get("method") == "forward3"
            and b.get("steps") == (1 if smoke else 32)
            and (v.parent / "payload/bind.json").is_file()
        ):
            continue
        p = v.parent / "payload"
        spec = read(p / "bind.json")
        assert spec["method"] == "forward3" and spec["parent"] == BASE
        assert all(sha(p / k) == h for k, h in spec["sha"].items())
        assert (
            sha(p / "original.py") == PINS[J / "payload/learn.py"]
            and sha(p / "gpu.py") == PINS[J / "payload/gpu.py"]
        )
        assert sha(p / "fit.jsonl") == PINS[J / "payload/fit.jsonl"]
        return v.parent
    raise RuntimeError("Waiting for deterministic B0 control to be verified")


def prepare(job, kind, mode, arm):
    assert __debug__
    job.mkdir(parents=True, exist_ok=False)
    try:
        smoke = mode == "smoke"
        assert (
            arm in ("select", "math", "other", "neutral", "brief")
            if kind == "fit"
            else arm == "probe"
        )
        log(job, "preparing", kind=kind, smoke=smoke, treatment=arm)
        local = job / "source"
        local.mkdir()
        for f in SRC.iterdir():
            if f.suffix in {".py", ".psv", ".md"}:
                shutil.copyfile(f, local / f.name)
        panel, base, dev, stats = build()
        dump(job / "preflight.json", stats)
        lines(job / "panel.jsonl", panel)
        cfg = plan(kind, arm, smoke, panel, base, dev)
        dump(job / "plan.json", cfg)
        payload = job / "payload"
        payload.mkdir()
        shutil.copyfile(J / "payload/code.zip", payload / "code.zip")
        if kind == "probe":
            archived = rows(DK / "draft01/result/draft.jsonl")
            # Keep the trajectory and next-digit checks out of all chat messages.
            lines(
                payload / "probe.jsonl",
                [
                    dict(
                        {
                            k: x[k]
                            for k in (
                                "id",
                                "messages",
                                "choice",
                                "citation",
                                "trajectory",
                                "lengths",
                            )
                        },
                        archived_public=y["prompt"],
                    )
                    for x, y in zip(panel, archived, strict=True)
                ],
            )
            shutil.copyfile(SRC / "gpu.py", payload / "gpu.py")
        else:
            control = reference_control(smoke)
            for fn in ("gpu.py", "learn.py", "original.py"):
                shutil.copyfile(control / "payload" / fn, payload / fn)
            # Neither diagnostic choices nor archived responses enter the online training record.
            lines(
                payload / "fit.jsonl",
                [
                    dict(x, teacher=info["messages"][arm])
                    for x, info in zip(base, panel, strict=True)
                ],
            )
            lines(payload / "dev.jsonl", dev)
        for f in payload.glob("*.py"):
            ast.parse(f.read_text(encoding="utf-8-sig"))
        bind = {
            "arm": ("probe" if kind == "probe" else "joint"),
            "kind": kind,
            "parent": BASE,
            "treatment": arm,
            "smoke": smoke,
            "plan": sha(job / "plan.json"),
            "arms": list(ARMS),
            "sha": {p.name: sha(p) for p in sorted(payload.iterdir())},
        }
        if kind == "fit":
            assert sha(payload / "dev.jsonl") == sha(control / "payload/dev.jsonl")
            bind.update(
                method="forward3",
                control=control.name,
                control_verified=sha(control / "verified.json"),
            )
        if not smoke:
            bind["smoke_verified"] = eligible_smoke(bind)
            if not bind["smoke_verified"]:
                raise RuntimeError(
                    "Same exact payload requires a verified technical batch first"
                )
        dump(payload / "bind.json", bind)
        dump(
            job / "prepared.json",
            {
                "bind": sha(payload / "bind.json"),
                "panel": sha(job / "panel.jsonl"),
                "plan": sha(job / "plan.json"),
                "smoke": smoke,
                "kind": kind,
                "treatment": arm,
            },
        )
        log(job, "prepared", payload=str(payload))
        print(payload, stats, flush=True)
    except BaseException:
        log(job, "prepare_failed", trace=traceback.format_exc())
        raise


def main():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="command", required=True)
    make = subs.add_parser("prepare")
    make.add_argument("stage")
    make.add_argument("kind", choices=["probe", "fit"])
    make.add_argument("mode", choices=["smoke", "full"])
    make.add_argument(
        "--arm", choices=["select", "other", "neutral", "math", "brief"], default=None
    )
    confirm = subs.add_parser("verify")
    confirm.add_argument("stage")
    a = p.parse_args()
    job = stage(a.stage)
    if a.command == "prepare":
        prepare(
            job, a.kind, a.mode, a.arm or ("probe" if a.kind == "probe" else "math")
        )
    else:
        from .audit import verify

        try:
            report = verify(job)
            log(job, "verified", **report)
            print(report)
        except BaseException:
            log(job, "verify_failed", trace=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
