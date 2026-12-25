import shutil
import sys
import time

from ..opd_evolution_research.adaptive.bridge import Bridge
from ..skill_evolution.transfer import host
from . import (
    ARMS,
    BASE,
    PRE,
    SRC,
    R,
    dump,
    hidden,
    lines,
    load,
    read,
    rows,
    sha,
)

parent = "$HOME/opsd-bupt/runs/matched420_bupt_20261215_r1/sft420/adapter"


def connect(root=R, port=21592, uuid="GPU-8c0948a6-c2e0-57ec-9b05-beabc254d42b"):
    hidden()
    a = dict(host=host, port=port, uuid=uuid)
    assert a["host"] == host
    ctl = Bridge(root, host, int(a["port"]), a["uuid"])
    s = ctl.ship
    ck = s.ssh(
        s.identity()
        + f"cd {parent}; sha256sum adapter_model.safetensors; nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv"
    )
    assert ck.startswith(BASE)
    print(ck)
    # Each instance has its own GPU but shares $HOME. Retain both guards keyed by device.
    import inspect

    scope = vars(s).copy()
    for obj in (s.launch, Bridge.queue):
        body = (
            inspect.getsource(obj)
            .replace(
                ".math_teacher_1218.lock", ".math_teacher_1218_" + a["uuid"] + ".lock"
            )
            .replace("experiment-gpu.lock", "experiment-" + a["uuid"] + ".lock")
        )
        scope["line"] = __import__(
            "scripts.experiments.opd_evolution_research.adaptive.panel",
            fromlist=["line"],
        ).line
        if obj is Bridge.queue:
            body = "if True:\n" + body
        exec(compile(body, "<device_guard>", "exec"), scope)
    s.launch = scope["launch"]
    ctl.queue = scope["queue"].__get__(ctl)
    return ctl


def spawn(ctl, tag, arm, smoke, fit, dev):
    s = ctl.ship
    job = R / tag
    if (job / "verified.json").exists():
        assert read(job / "verified.json")["arm"] == arm
        return
    if not (job / "launched.json").exists():
        while ctl.queue():
            print("waiting for GPU", time.ctime())
            time.sleep(22)
        p = job / "payload"
        p.mkdir(parents=True)
        for k in ["gpu.py"] + ([] if arm in ("draft", "revise") else ["learn.py"]):
            shutil.copyfile(SRC / k, p / k)
        assert (
            sha(PRE / "code.zip")
            == "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e"
        )
        shutil.copyfile(PRE / "code.zip", p / "code.zip")
        lines(p / "fit.jsonl", fit)
        lines(p / "dev.jsonl", dev)
        dump(
            p / "bind.json",
            dict(
                arm=arm,
                smoke=smoke,
                sha={f.name: sha(f) for f in p.iterdir()},
                parent=BASE,
                plan=sha(R / "plan.json"),
            ),
        )
        cmd = (
            'flock -n -E 96 "$HOME/opsd-bupt/experiment-GPU-8c0948a6-c2e0-57ec-9b05-beabc254d42b.lock" '
            + s.PY
            + " -B -u gpu.py "
            + s.MODEL
            + " "
            + parent
        )
        s.launch(job, p, cmd, 5400)
    if not (job / "returned.json").exists():
        s.collect(job, read(job / "launched.json")["remote"], 5400)
    assert read(job / "returned.json")["exit"] == 0
    result = job / "result"
    m = read(result / "done.json")
    assert m["teacher"] == BASE and m["arm"] == arm and m["smoke"] == smoke
    train = arm in ARMS
    filename = "responses" if train else arm
    ans = rows(result / (filename + ".jsonl"))
    expected = dev if train else fit
    if smoke:
        expected = expected[:4]
    assert [x["id"] for x in expected] == [v["id"] for v in ans] and all(
        len(x["tokens"]) <= 192 for x in ans
    )
    if train:
        from .checks import check_train

        check_train(job, arm, smoke)
    elif arm == "draft" and not smoke:
        lines(R / "draft.jsonl", ans)
    dump(
        job / "verified.json",
        dict(
            arm=arm,
            sha=sha(result / (filename + ".jsonl")),
            n=len(ans),
            steps=m["steps"],
            empty=sum(not x["content"].strip() for x in ans),
        ),
    )
    print(tag, "verified", len(ans))


if __name__ == "__main__":
    fit, dev = load()
    ctl = connect()
    for arg in sys.argv[1:]:
        tag, arm, mode = arg.split(":")
        smoke = mode == "smoke"
        if arm == "draft":
            inp = [{k: x[k] for k in ["public", "prediction", "id"]} for x in fit]
        else:
            inp = rows(R / (arm + ".jsonl"))
        if not smoke:
            assert any(read(f)["arm"] == arm for f in R.glob("smoke*/verified.json"))
        spawn(ctl, tag, arm, smoke, inp, dev)
