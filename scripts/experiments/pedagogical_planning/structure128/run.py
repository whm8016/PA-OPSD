import sys, shutil, traceback, random
from pathlib import Path
from .build import ROOT, save, sha, load, PIN, TOK, Tokenizer
from ..qwen_md import job
from collections import defaultdict

HERE = Path(__file__).parent


def pack(out, mode, parent=None):
    d = ROOT / "data02"
    for f in ["panel.json", "math.json", "hold.json", "answers.json", "students.json"]:
        assert sha(d / f) == sha(ROOT / "data01" / f)
    m = load(d / "verified.json")
    for f, h in m["files"].items():
        assert sha(d / f) == h
    p = out / "payload"
    p.mkdir()
    math = load(d / "math.json")
    students = load(d / "students.json")
    train = load(d / "train.json")
    test = load(d / "hold.json")
    resume = None
    if mode == "short":
        train = [
            next(x for x in math if x["task"] == k) for k in ["relation", "choose0"]
        ] + [students[0], max(train, key=lambda r: len(r["tokens"]) + len(r["prompt"]))]
        test = [
            next(x for x in test if x["task"] == k)
            for k in ("relation", "choose0", "choose1")
        ]
    elif mode in ("math", "balanced"):
        train = math * 2 + [v for v in math if v["task"].startswith("choose")][:2]
        random.Random(42).shuffle(train)
        if mode == "balanced":
            train = balance(train)
    elif mode in ("deploy", "resume_short"):
        assert load(ROOT / "selection02/selection.json")["parent"] == parent
        assert load(ROOT / "align02/summary.json")["students"] == 128
        base = ROOT / parent / "result"
        resume = load(base / "update.json")["final"]
        assert resume == load(base / "reload.json")["reloaded"]
        shutil.copy(
            base / "adapter/adapter_model.safetensors", p / "parent.safetensors"
        )
        if mode == "resume_short":
            train = [
                next(x for x in math if x["task"] == k) for k in ["relation", "choose0"]
            ] + [
                students[0],
                max(train, key=lambda r: len(r["tokens"]) + len(r["prompt"])),
            ]
            test = [
                next(x for x in test if x["task"] == k)
                for k in ("relation", "choose0", "choose1")
            ]
        else:
            train = students + train
    elif mode == "plain":
        test = []
    else:
        raise ValueError(mode)
    assert len(train) % 4 == 0 and not {r["i"] for r in train} & {r["i"] for r in test}
    save(
        out / "samples.json",
        dict(
            train=[[v["i"], v["task"]] for v in train],
            test=[[v["i"], v["task"]] for v in test],
            inputs=sha(d / "verified.json"),
        ),
    )
    save(p / "train.json", train)
    save(p / "test.json", test)
    shutil.copy(PIN, p / "pin.json")
    shutil.copy(HERE / "worker.py", p)
    save(
        p / "config.json",
        dict(
            mode=mode,
            seed=42,
            lr=6e-5 if resume else 1e-4,
            accum=4,
            short=mode.endswith("short"),
            before=mode in ("math", "short", "resume_short"),
            resume=resume,
            files={f.name: sha(f) for f in p.iterdir()},
        ),
    )
    return p


def balance(train):
    """Only replace the 136 relation rows. Keep all other records and positions."""
    tok = Tokenizer.from_file(str(TOK))
    pool = defaultdict(dict)
    for x in train:
        if x["task"] == "relation":
            y = tok.decode(x["tokens"]).splitlines()[0]
            pool[y][x["i"]] = x
    rng = random.Random(42)
    items = []
    for name, n in [("同构", 45), ("变式", 46), ("步骤", 45)]:
        values = list(pool[name].values())
        assert values and len(values) <= n
        while n:
            rng.shuffle(values)
            items += values[:n]
            n = max(0, n - len(values))
    rng.shuffle(items)
    result = [items.pop() if v["task"] == "relation" else v for v in train]
    assert not items
    return result


def main():
    tag, mode, *args = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        job.ROOT = ROOT
        p = pack(out, mode, *[a for a in args if a != "local"])
        if "local" not in args:
            job.remote(out, p, "short" if mode == "short" else "full")
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise


if __name__ == "__main__":
    main()
