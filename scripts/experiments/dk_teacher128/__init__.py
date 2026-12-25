import ctypes
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

O = Path("outputs/pa_opsd")
R = O / "dk_teacher128_20261220_r1"
SRC = Path(__file__).parent
MATCH = O / "matched420_bupt_20261215_r1/panel01/inputs"
PANEL = O / "pedagogical_planning/structure128_20261220_r1/data01/panel.json"
PRE = O / "adaptive_tutor/repair_1219_02/prepared"
BASE = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"
ARMS = ["continue", "demo", "joint", "feedback"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text("utf8"))


def rows(p):
    return [json.loads(l) for l in Path(p).read_text("utf8").splitlines()]


def dump(p, d):
    with Path(p).open("x", encoding="utf8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1, allow_nan=False)


def lines(p, ls):
    with Path(p).open("x", encoding="utf8") as f:
        for x in ls:
            print(json.dumps(x, ensure_ascii=False, allow_nan=False), file=f)


def hidden():
    assert (
        __debug__
        and not ctypes.windll.kernel32.GetConsoleWindow()
        and os.environ["PYTHONHASHSEED"] == "0"
    )


def launch(mod, args):
    tag = datetime.datetime.now().strftime("%H%M%S_%f") + "_" + mod
    log = R / (tag + ".log")
    with log.open("xb") as f:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                "-X",
                "utf8",
                "-m",
                __package__ + "." + mod,
                *args,
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"},
        )
    dump(
        R / (tag + ".start.json"), dict(args=args, pid=proc.pid, mod=mod, log=str(log))
    )
    print(proc.pid, log)


def header(x):
    return x["public"][1]["content"].split("\n学情记录\n")[0]


def card(x):
    return json.loads(
        x["public"][1]["content"].split("学情记录\n")[1].split("\n预测诊断")[0]
    )


def qid(x):
    return header(x).splitlines()[1].strip("[]")


def load():
    p = read(R / "plan.json")
    for f, d in p["files"].items():
        assert sha(R / f) == d
    return rows(R / "fit.jsonl"), rows(R / "dev.jsonl")


def build():
    assert (
        sha(MATCH / "manifest.json")
        == "38621e9b2813a16ad89723948519c979c69026e6417cfff6aabdc37022da0736"
    )
    m = read(MATCH / "manifest.json")
    for k in ("sft420", "neutral420", "dev"):
        assert sha(MATCH / (k + ".jsonl")) == m["hashes"][k]
    st = read(PANEL)
    assert st["fit"] == read(PANEL.parents[1] / "data02/panel.json")["fit"]
    a = rows(O / "grounded_opd_bupt_20261215_r1/panel01/train.jsonl")
    gold = rows(MATCH / "sft420.jsonl")
    assert len(a) == len(gold) == 420 and all(
        all(x[k] == v for k, v in y.items()) for x, y in zip(a, gold)
    )
    by = {x["id"]: x for x in a}
    f = [by[k] for k in st["fit"]]
    d = rows(MATCH / "dev.jsonl")
    assert (
        len(f) == len(set(st["fit"])) == 128
        and len(d) == 140
        and set(st["dev"]) == {x["id"] for x in d}
    )
    assert not {qid(x) for x in a} & {qid(x) for x in d}
    assert not {x["id"].split("|")[0] for x in a} & {x["id"].split("|")[0] for x in d}
    removed = []
    for i, x in enumerate(f + d):
        c = card(x)
        old = c["可引用历史"]
        t = header(x).split("时间: ")[-1].splitlines()[0]
        assert all(h.split("时间: ")[-1].splitlines()[0] < t for h in old)
        new = [h for h in old if h.splitlines()[0] != "[" + qid(x) + "]"]
        if new != old:
            c["可引用历史"] = new
            u = x["public"][1]["content"]
            v = (
                u.split("学情记录\n")[0]
                + "学情记录\n"
                + json.dumps(c, ensure_ascii=False)
                + "\n预测诊断"
                + u.split("\n预测诊断")[1]
            )
            if "teacher" in x:
                assert x["teacher"][1]["content"].startswith(u)
                x["teacher"][1]["content"] = v + x["teacher"][1]["content"][len(u) :]
            x["public"][1]["content"] = v
            removed.append(i)
        assert x["prediction"] in x["public"][1]["content"]
    lines(R / "fit.jsonl", f)
    lines(R / "dev.jsonl", d)
    cfg = dict(
        files={k: sha(R / k) for k in ["fit.jsonl", "dev.jsonl"]},
        manifest=str(PANEL),
        panel=sha(PANEL),
        parent=BASE,
        seed=42,
        lr=5e-5,
        arms=ARMS,
        batch=4,
        steps=32,
        fit=128,
        dev=140,
        filtered_same_item_index_fit_then_dev=removed,
        fit_questions=len({qid(x) for x in f}),
        dev_questions=len({qid(x) for x in d}),
        teacher_calls=256,
        content_cap=600,
        content_retry_cap=40,
        model="deepseek-v4-flash",
        primary="feedback vs joint, paired four dimensions",
        secondary="demo vs continue",
        no_sealed=True,
    )
    dump(R / "plan.json", cfg)
    print(cfg)
