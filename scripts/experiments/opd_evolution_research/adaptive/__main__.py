"""Freeze once. No network at prepare. Explicit forward and separate, scoped authority for paid stages."""

import argparse
import os
import re
import traceback
from datetime import datetime

from ..endpoint import measure
from . import study
from .bridge import Bridge, job, origin, package, sources
from .loop import cycle, generate
from .panel import BASE, HERE, RUN, dump, inputs, line, read, rows, sha, split
from .policy import pack
from .review import CAP, Reviewer, deck


def stamp():
    return datetime.now().astimezone().isoformat()


def code():
    from pathlib import Path

    from ...skill_evolution import transfer
    from ...study_cards import classifier_content
    from ...study_cards.math_teacher import ship
    from .. import budget, common, content_deck, history_audit, pattern_candidates

    files = (
        list(HERE.glob("*.py"))
        + list(sources().values())
        + [
            Path(x.__file__)
            for x in (
                common,
                content_deck,
                budget,
                classifier_content,
                ship,
                transfer,
                history_audit,
                pattern_candidates,
            )
        ]
    )
    return {str(f.resolve()): sha(f) for f in files}


def prepare(root):
    people, _ = inputs()
    panels, stats = split(people)
    raw = rows(BASE / "gold_split_20261120/development/train.jsonl")
    gold = {
        x["sample_id"]: x["teacher_privileged"]["gold_reference"]["diagnosis"]
        for x in raw
    }
    for k, t in panels.items():
        for x in t:
            line(
                root / "samples.jsonl",
                dict(
                    role=k,
                    **{
                        f: x[f]
                        for f in ("id", "idx", "q", "cluster", "prior", "warm", "tags")
                    },
                ),
            )
        assert (
            not k.endswith("confirm")
            or stats["panels"][k]["warm"] == stats["panels"][k]["exposed"] == 0
        )
    seq = [x for vs in panels.values() for x in vs]
    diag = measure([gold[x["id"]] for x in seq], [x["tags"][3] for x in seq])
    dump(
        root / "diagnosis.json",
        dict(scope="诊断单项离线复核，沿用既有固定预测，非模型更新效果", api=0, **diag),
    )
    probe = [pack(x) for x in panels["r1_source"][:4]]
    directory = root / "preview"
    directory.mkdir()
    p = package(directory, probe, dict(P=job(origin())), "forward")
    dump(
        root / "plan.json",
        dict(
            stats=stats,
            code=code(),
            manifest=sha(root / "samples.jsonl"),
            pilot=sha(p / "bind.json"),
            origin=origin(),
            upstream=deck.UPSTREAM,
            grader=deck.GRADER,
            provider=deck.GATEWAY,
            model=deck.MODEL,
            cap=CAP,
            rounds=2,
            seed=42,
            batch=4,
            lr=5e-5,
            reply_cap=448,
            train_cap=224,
            eval_batch=6,
            rule="3 source clusters, 3 hit clusters, positive paired vs P and C, then simultaneous 98.75% cluster intervals, safety veto",
            objective="direct forward KL only, fixed joint42, student sample, no reference prefix",
            train_only=True,
            api=0,
            updates=0,
        ),
    )
    return dict(
        status="prepared", api=0, updates=0, n=len(seq), plan=sha(root / "plan.json")
    )


def load(root):
    plan = read(root / "plan.json")
    assert (
        plan["manifest"] == sha(root / "samples.jsonl")
        and plan["code"] == code()
        and plan["origin"] == origin()
    )
    data, refs = inputs()
    panels = {}
    for s in rows(root / "samples.jsonl"):
        x = data[s["idx"]]
        assert all(x[k] == v for k, v in s.items() if k != "role")
        panels.setdefault(s["role"], []).append(x)
    if plan.get("variant"):
        from .induction import enrich

        panels = {k: [enrich(x) for x in xs] for k, xs in panels.items()}
    return panels, refs


def main():
    a = argparse.ArgumentParser()
    a.add_argument(
        "command",
        choices=[
            "prepare",
            "prepare-v2",
            "probe",
            "run",
            "forward",
            "screen",
            "learn",
            "evolve",
        ],
    )
    a.add_argument("--source")
    a.add_argument("--pilot", action="store_true")
    a.add_argument("name")
    for k in ("host", "uuid", "authorize"):
        a.add_argument("--" + k)
    a.add_argument("--port", type=int)
    opt = a.parse_args()
    if not __debug__ or not re.fullmatch("[a-z0-9_]+", opt.name):
        raise ValueError("invalid invocation")
    root = RUN / opt.name
    if opt.command in ("prepare", "prepare-v2"):
        root.mkdir(parents=True)
    if not root.is_dir():
        raise FileNotFoundError(root)
    if os.name == "nt":
        import msvcrt

        lock = (root / "control.lock").open("a+b")
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    attempt = root / (
        "attempt_" + datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    )
    attempt.mkdir()
    dump(attempt / "start.json", dict(time=stamp(), mode=opt.command, code=code()))
    gpu = None
    try:
        if opt.command == "prepare-v2":
            status = study.prepare(root, opt.source, code(), opt.pilot)
        elif opt.command == "prepare":
            status = prepare(root)
        elif opt.command == "screen":
            assert os.environ["PYTHONHASHSEED"] == "0"
            study.check_stage(root, opt.command)
            panels, refs = load(root)
            status = study.execute(root, attempt, panels, refs, None, opt)
        else:
            assert (
                os.environ["PYTHONHASHSEED"] == "0"
                and opt.host
                and opt.port
                and opt.uuid
            )
            study.check_stage(root, opt.command)
            panels, refs = load(root)
            if opt.command == "run":
                assert (root / "probe/returned.json").is_file() and not (
                    root / "completed.json"
                ).exists()
                judge = Reviewer(root, opt.authorize)
            gpu = Bridge(root, opt.host, opt.port, opt.uuid)
            probe = [pack(x) for x in panels["r1_source"][:4]]
            result = generate(gpu, "probe", probe, dict(P=job(origin())))
            assert len(result) == 4 and all(v.strip() for v in result.values())
            status = dict(status="probe_verified", api=0, updates=0)
            if opt.command == "run":
                receipt = cycle(attempt, panels, refs, gpu, judge)
                status = dict(
                    status="done",
                    accepted=receipt["accepted"],
                    trained=receipt["trained"],
                    calls=len(list(judge.path.glob("*.claim"))),
                    lineage=str(attempt / "lineage.json"),
                )
                dump(root / "completed.json", status)
            elif opt.command != "probe":
                status = study.execute(root, attempt, panels, refs, gpu, opt)
        dump(attempt / "done.json", dict(time=stamp(), **status))
        print(status)
    except BaseException:
        dump(attempt / "failed.json", dict(time=stamp(), error=traceback.format_exc()))
        raise
    finally:
        if gpu:
            state = gpu.queue()
            print("queue after stage", state, flush=True)
            if (
                not state
                and (
                    (opt.command == "run" and (root / "completed.json").is_file())
                    or (
                        opt.command in ("forward", "learn", "evolve")
                        and (root / (opt.command + "_done.json")).is_file()
                    )
                )
                and not gpu.queue()
            ):
                import subprocess
                import sys

                message = "自进化任务已结束，回传已核验，GPU 和队列当前空闲。如暂时不用，请在北邮平台执行 停止 → 释放资源，并在回收站核对实例。"
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        'import ctypes,sys;ctypes.windll.user32.MessageBoxW(None,sys.argv[1],"OPSD",0x00010000)',
                        message,
                    ],
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                dump(attempt / "reminder.json", dict(pid=process.pid, released=False))


if __name__ == "__main__":
    main()
