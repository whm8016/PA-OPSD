"""Generate reproducible flat jobs, then verify the returned LoRA lineage and deployment tokens."""

import ctypes
import os
import re
import shutil
import subprocess

from ..common import DIR, parent_check
from .panel import FROZEN, HERE, dump, line, read, rows, sha


def frozen():
    assert (
        sha(FROZEN / "bind.json")
        == "5dd4c30465fb2c44211634b2ca34d958aa30c7580096ddc5754633f635b8215f"
    )
    b = read(FROZEN / "bind.json")
    assert b["snapshot"] == parent_check()
    return b


def sources():
    b = frozen()
    files = {n: FROZEN / n for n in ("pin.json", "base.sha", "gpu.py", "lib.py")}
    files.update(
        {n: DIR.parent / "action_distillation" / n for n in ("train.py", "v3.py")}
    )
    files.update(
        {
            "tutor_steps.py": DIR / "tutor_steps.py",
            "free_gpu.py": DIR / "free_gpu.py",
            "gpu_shared.py": DIR.parent / "study_cards/math_teacher/gpu_shared.py",
        }
    )
    for n, f in files.items():
        assert sha(f) == b["files"][n], n
    return dict(
        files,
        **{
            "cycles.py": DIR.parent / "action_distillation/cycles.py",
            "adaptive_worker.py": HERE / "worker.py",
        },
    )


def origin():
    b = frozen()
    return dict(weights=b["snapshot"], files=b["parent"])


def job(parent, read="P", train=False):
    return {"from": parent, "train": train, "read": read}


def package(folder, tasks, jobs, mode):
    b = frozen()
    p = folder / "payload"
    p.mkdir()
    for n, f in sources().items():
        shutil.copyfile(f, p / n)
        if n.endswith(".py"):
            compile(f.read_text("utf8"), n, "exec")
    assert tasks and len(tasks) == len(set(x["idx"] for x in tasks))
    for x in tasks:
        allowed = {"idx", "q", "prompts"}
        if "mix" in x:
            allowed.add("mix")
            assert mode in ("short", "formal") and set(x["mix"]) == set(jobs) == {
                "E",
                "C",
                "U",
            }
            assert 0 < x["mix"]["E"] == x["mix"]["C"] < 1 and x["mix"]["U"] == 1
            assert x["prompts"]["U"] == x["prompts"]["E"]
        assert set(x) == allowed
        line(p / "tasks.jsonl", x)
    updates = 0
    for a, j in jobs.items():
        if j["train"]:
            assert len(tasks) % 4 == 0 and all(a in x["prompts"] for x in tasks)
            updates += len(tasks) // 4
    assert mode in ("formal", "short", "forward")
    if mode == "short":
        assert len(tasks) == 4 and updates == len(jobs)
    if mode == "forward":
        assert updates == 0
    dump(
        p / "bind.json",
        dict(
            base=b["base"],
            parent=b["parent"],
            snapshot=b["snapshot"],
            entry="cycles.py adaptive",
            seed=42,
            lr=5e-5,
            batch=4,
            cap=224,
            eval_cap=448,
            eval_batch=6,
            api=0,
            size=len(tasks),
            stage=folder.name,
            mode=mode,
            jobs=jobs,
            planned_updates=updates,
            files={f.name: sha(f) for f in p.iterdir()},
        ),
    )
    return p


def verify(folder, tasks, jobs):
    p = folder / "payload"
    r = folder / "result"
    b = read(p / "bind.json")
    ret = read(folder / "returned.json")
    assert ret["exit"] == 0 and sha(folder / "return.tar") == ret["archive"]
    for k, d in ret["files"].items():
        assert sha(folder / k) == d
    for k, d in b["files"].items():
        assert sha(p / k) == d
    assert b["jobs"] == jobs and rows(p / "tasks.jsonl") == tasks
    cfg = read(r / "config.json")
    done = read(r / "done.json")
    assert read(r / "status.json")["status"] == "done" and cfg["sha"] == sha(
        p / "bind.json"
    )
    assert (
        cfg["snapshot"] == done["teacher"] == b["snapshot"]
        and done["updates"] == b["planned_updates"]
    )
    assert cfg["api"] == done["api"] == 0
    answer = {}
    expected = {}
    models = {}
    lookup = {x["idx"]: x for x in tasks}
    for a, j in jobs.items():
        w = j["from"]["weights"]
        if not j["train"]:
            expected[a] = (w, j["read"])
            continue
        m = done["models"][a]
        assert (
            m["trial"] == folder.name
            and m["key"] == a
            and m["change"]["effective_l2"] > 0
        )
        assert all(sha(r / a / k) == d for k, d in m["files"].items())
        if b["mode"] == "short":
            expected[a + "before"] = (w, "P")
            expected[a + "after"] = (m["weights"], "P")
        steps = [s for s in rows(r / "steps.jsonl") if s["arm"] == a]
        rolls = [s for s in rows(r / "rollouts.jsonl") if s["arm"] == a]
        assert len(steps) * 4 == len(rolls) == len(tasks)
        for no, s in enumerate(steps, 1):
            assert (
                s["before"] == w != s["after"]
                and s["step"] == no
                and s["lr"] == b["lr"]
                and s["norm"] > 0
            )
            assert (
                s["teacher"] == b["snapshot"]
                and s["teacher_drift"] == 0
                and s["student_drift"] > 0
            )
            w = s["after"]
        assert w == m["weights"]
        for k, (s, x) in enumerate(zip(rolls, tasks, strict=True)):
            assert (
                s["idx"] == x["idx"]
                and s["step"] == 1 + k // 4
                and s["student"] == steps[k // 4]["before"]
            )
            assert (
                s["teacher"] == b["snapshot"]
                and s["scale"] == 0.25
                and s["seed"] == 42 + s["step"]
            )
            assert (
                s["prompt"] == x["prompts"]["P"]["ids"]
                and s["privileged"] == x["prompts"][a]["ids"]
            )
            assert s["offsets"] == [len(s["prompt"]) - 1, len(s["privileged"]) - 1]
            if "mix" in x:
                assert s["mix_weight"] == x["mix"][a]
            assert s["gradient"]["active"] > 0 and len(s["tokens"]) == len(
                s["gradient"]["norms"]
            )
        models[a] = {k: m[k] for k in ("trial", "key", "files", "weights")}
    if expected:
        for v in rows(r / "outputs.jsonl"):
            a = v["arm"]
            i = v["idx"]
            w, tag = expected[a]
            prompts = lookup[i]["prompts"]
            assert (a, i) not in answer and v["weights"] == w
            assert v["prompt"] == prompts.get(tag, prompts["P"])["ids"]
            assert (
                v["params"]["max_new_tokens"] == b["eval_cap"] == 448
                and not v["params"]["do_sample"]
            )
            index = next(k for k, x in enumerate(tasks) if x["idx"] == i)
            start = index // b["eval_batch"] * b["eval_batch"]
            width = max(
                len(p["ids"])
                for x in tasks[start : start + b["eval_batch"]]
                for p in x["prompts"].values()
            )
            assert v["position"] == index - start and v["offsets"] == [
                width - len(v["prompt"]),
                len(v["prompt"]),
            ]
            from ..common import tokenizer

            assert (
                tokenizer().decode(v["tokens"], skip_special_tokens=True)
                == v["content"]
            )
            answer[a, i] = v["content"]
        assert len(answer) == len(expected) * len(tasks)
    if models:
        # Same parent and seed must have produced exactly the same first student batch.
        roll = rows(r / "rollouts.jsonl")
        assert (
            len(roll) == 4 * done["updates"]
            and len(rows(r / "steps.jsonl")) == done["updates"]
        )
        assert jobs["E"]["from"] == jobs["C"]["from"]

        def first(a):
            return [v["tokens"] for v in roll if v["step"] == 1 and v["arm"] == a]

        assert all(
            first("E") == first(a) and jobs[a]["from"] == jobs["E"]["from"]
            for a in jobs
        )
        if b["mode"] == "short":
            for x in tasks:
                assert answer["Ebefore", x["idx"]] == answer["Cbefore", x["idx"]]
                assert all(answer[a + "after", x["idx"]].strip() for a in jobs)
    return answer, models


class Bridge:
    def __init__(self, root, host, port, uuid):
        assert os.name == "nt" and not ctypes.windll.kernel32.GetConsoleWindow()
        assert (
            re.fullmatch(r"[\w.-]+@[\w.-]+", host)
            and not host.startswith("-")
            and 0 < port < 65536
        )
        assert re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid)
        from ...skill_evolution.transfer import call, opts
        from ...study_cards.math_teacher import ship

        if host == "EXAMPLE_USER@gpu.example.invalid" and port == 21647:
            opts = [*opts, "-o", "HostKeyAlias=[gpu.example.invalid]:21592"]
        self.ship = ship
        self.root = root
        ship.host = host
        ship.ssh = lambda cmd: call("ssh", *opts, "-p", str(port), host, cmd)
        ship.scp = lambda a, b: call(
            "scp", *opts, "-q", "-P", str(port), str(a), str(b)
        )
        ship.identity = lambda: (
            'set -eu; umask 077; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '
            + uuid
            + "; "
        )
        ship.WHERE = "opsd-bupt/runs/adaptive_" + root.name
        assert re.fullmatch("[a-z0-9_]+", root.name)
        self.adapter = (
            "$HOME/opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter"
        )
        self.prefix = (
            'flock -n -E 96 "$HOME/opsd-bupt/experiment-gpu.lock" '
            + ship.PY
            + " -B -u cycles.py adaptive "
            + ship.MODEL
            + " "
            + self.adapter
        )
        b = frozen()
        digests = ship.ssh(
            ship.identity()
            + f"mkdir -p {ship.WHERE}; cd {ship.MODEL}; sha256sum "
            + " ".join(sorted(b["base"]))
            + "; cd "
            + self.adapter
            + "; sha256sum adapter_model.safetensors adapter_config.json"
        )
        assert {n: h for h, n in (s.split() for s in digests.splitlines())} == {
            **b["base"],
            **b["parent"],
        }
        check = ship.WHERE + "/check_" + sha(root / "plan.json")[:12]
        ship.scp(root / "plan.json", host + ":" + check)
        echo = root / ("echo" + str(len(list(root.glob("echo*.json")))) + ".json")
        ship.scp(host + ":" + check, echo)
        assert sha(echo) == sha(root / "plan.json")
        line(
            root / "access.jsonl",
            dict(
                host=host,
                port=port,
                uuid=uuid,
                roundtrip=True,
                flags=subprocess.CREATE_NO_WINDOW,
            ),
        )

    def queue(self):
        s = self.ship
        status = s.ssh(
            s.identity()
            + """nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
flock -n "$HOME/opsd-bupt/experiment-gpu.lock" true || echo locked"""
        )
        line(self.root / "queue.jsonl", dict(tasks=status))
        return status.strip()

    def __call__(self, name, tasks, jobs, mode="forward"):
        s = self.ship
        out = self.root / name
        if not out.exists():
            assert not self.queue(), "GPU or queue busy"
            out.mkdir()
            payload = package(out, tasks, jobs, mode)
            s.launch(out, payload, self.prefix, 7200)
        if not (out / "returned.json").exists():
            receipt = read(out / "launched.json")
            assert (
                receipt["command"] == self.prefix
                and receipt["remote"] == s.WHERE + "/" + name
            )
            s.collect(out, receipt["remote"], 7200)
        assert read(out / "payload/bind.json")["mode"] == mode
        answer, models = verify(out, tasks, jobs)
        if mode == "formal":
            pilot = self.root / name.replace("_fit", "_short")
            assert read(pilot / "result/done.json")["updates"] == len(jobs)
            for arm in jobs:
                ref = next(
                    x for x in rows(pilot / "result/steps.jsonl") if x["arm"] == arm
                )
                step = next(
                    x for x in rows(out / "result/steps.jsonl") if x["arm"] == arm
                )
                assert step["after"] == ref["after"] and step["before"] == ref["before"]
        return answer, models
