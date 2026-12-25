"""Local packaging and verification for independent V4 A–E runs.

The GPU driver and its pinned helpers come from the validated pi_trial22
payload. Only the warm-start adapter hashes change in its module archive.
"""
import json
import shutil
import zipfile
from pathlib import Path

from . import train_learn as learner
from .train_learn import _read as read, _rows as rows, _sha as sha, PARENT as PIN

B = Path("outputs/pa_opsd")
V4 = B / "teaching_v4_sft420_20261223_r1"
A = V4 / "train01_formal/result/adapter"
T = B / "pi_trial22_20261222_r1/queue01_A_short/payload"
PANEL = B / "pedagogical_planning/structure128_20261220_r1/data01/panel.json"
CFG = "3d16c22dc60ff00b7b06c8512bd40928b5789d28351365ec88f046412d1d5040"
SRC = Path(__file__).parent


def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=1)


def _driver(dst):
    assert sha(T/"bind.json") == "51d63c00e313d4d408e1cb06444422bcac4f4159003848ebbfac925ee9c3cff5"
    ref = read(T/"bind.json")
    assert sha(A/"adapter_model.safetensors") == PIN and sha(A/"adapter_config.json") == CFG
    for name in ("gpu.py", "corelearn.py", "deterministic.py", "prior.py"):
        assert sha(T/name) == ref["sha"][name]
        shutil.copyfile(T/name, dst/name)
    assert sha(T/"code.zip") == ref["sha"]["code.zip"]
    changed = 0
    with zipfile.ZipFile(T/"code.zip") as src, zipfile.ZipFile(dst/"code.zip", "x") as z:
        for name in src.namelist():
            b = src.read(name)
            if name.endswith("/plan_a/warm.py"):
                for old, new in ((ref["parent"], PIN),
                                 ("5a3078cbf11c8056625e5070cdc10dc051b189eeadab997fd5bc6e9f36d0ffa3", CFG)):
                    assert b.count(old.encode()) == 1
                    b = b.replace(old.encode(), new.encode())
                compile(b, name, "exec")
                changed += 1
            z.writestr(src.getinfo(name), b)
    assert changed == 1
    shutil.copyfile(SRC/"train_learn.py", dst/"learn.py")
    for file in dst.glob("*.py"):
        compile(file.read_bytes(), str(file), "exec")


def _inputs(materials, arm, short):
    assert __debug__ and arm in learner.SAMPLER and isinstance(short, bool)
    assert sha(PANEL) == "6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26"
    p = V4/"pack01/v4"
    assert sha(p/"sft420.jsonl") == "659d09bc32794cefbd79e6d37c7c9f4e65635c2a7a22e2a1e3e638fbaf81d80a"
    assert sha(p/"dev.jsonl") == "1bb7eb9dfde07dcefb8694ed018013af5312ff0d15e181660d4ea32a580a1561"
    assert sha(p/"tokens.jsonl") == "25095708821752e052fede4a0c163234af41e9a7aca7dcf7ccf3c11a50b83c40"
    base = {r["id"]:r for r in rows(p/"sft420.jsonl")}
    tgt = {r["id"]:r["target"] for r in rows(p/"tokens.jsonl")}
    fit, dev = rows(materials/"fit.jsonl"), rows(materials/"dev.jsonl")
    assert len(fit) == 128 and [r["id"] for r in fit] == read(PANEL)["fit"]
    assert len(dev) == 140 and dev == rows(p/"dev.jsonl")
    used = []
    for row in fit:
        key = row["id"]
        assert all(row[k] == v for k, v in base[key].items())
        assert row["full"] == tgt[key] and row["full"][-1] == 151645
        # An arm can only receive the teacher messages it will actually use.
        t = learner.teacher(row, arm)
        used.append(dict(base[key], full=row["full"], teachers={} if t is None else {arm:t}))
    return (used[:4], dev[:4]) if short else (used, dev)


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
