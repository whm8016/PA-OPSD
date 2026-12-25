"""Direct Qwen supervision on the exact official suffix of learn01."""

import sys, shutil, traceback, os
from pathlib import Path
from ..structure128 import build as b
from ..qwen_md import job

ROOT = b.ROOT.parent / "diagnosis128_20261220_r1"
HERE = Path(__file__).parent
PREV = b.ROOT / "learn01"
D = b.ROOT / "data02"
INITIAL = "dcc3aec62071b9dbad4f66c01a12eb0b6a2001fa5caeabf38b22dad25ea807b0"
PORTS = {"21647": job.UUID, "21592": "GPU-79418353-64b7-50fa-90c9-0d36c9aafdda"}


def remote(out, p, mode):
    port = os.environ.get("TUTOR_CLAIMS_PORT", "21647")
    job.ROOT = ROOT
    if os.environ.get("DIAG_WAIT") == "1":
        import time, datetime
        from ...study_cards.math_teacher import ship, access

        assert access.PORT == port
        until = time.monotonic() + 14400
        cmd = """set -eu
nvidia-smi --query-gpu=uuid --format=csv,noheader
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
flock -n "$HOME/opsd-bupt/experiment-gpu.lock" true || echo locked
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218.lock" true || echo locked"""
        cmd += f'\nflock -n "$HOME/opsd-bupt/experiment-{PORTS[port]}.lock" true || echo locked\n'
        cmd += f'flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_{PORTS[port]}.lock" true || echo locked'
        while time.monotonic() < until:
            try:
                status = ship.ssh(cmd).strip().splitlines()
                assert status[0] == PORTS[port], status
            except RuntimeError as err:
                status = ["offline", str(err)[-120:]]
            with (out / "waiting.jsonl").open("a", encoding="utf8") as f:
                b.line(f, dict(at=str(datetime.datetime.now()), port=port, info=status))
            if len(status) == 1:
                break
            time.sleep(15)
        else:
            raise TimeoutError("no idle GPU")
    return job.remote(out, p, mode, port=port, uuid=PORTS[port], per_card=True)


def panel():
    m = b.load(D / "verified.json")
    for name in ("train.json", "panel.json", "students.json"):
        assert b.sha(D / name) == m["files"][name]
    assert b.sha(D / "panel.json") == b.sha(b.ROOT / "data01/panel.json")
    src = b.LAST / "local_only.jsonl"
    assert b.sha(src) == m["sources"][str(src)]
    ids = b.load(D / "panel.json")
    fit = ids["fit"]
    tr = b.load(D / "train.json")
    pool = {r["i"]: r for r in b.rows(src) if r["split"] in ("fit", "hold", "dev")}
    assert sum(x["split"] in ("fit", "hold") for x in pool.values()) == 420
    assert [pool[r["i"]]["id"] for r in tr] == fit
    assert all(pool[r["i"]]["split"] == "fit" and r["i"] < 420 for r in tr)
    assert len(tr) == len(set(fit)) == len(set(k.split("||")[0] for k in fit)) == 128
    assert len(set(ids["dev"])) == 140
    assert not set(k.split("||")[0] for k in fit) & set(
        k.split("||")[0] for k in ids["dev"]
    )
    assert not {pool[r["i"]]["q"] for r in tr} & {
        x["q"] for x in pool.values() if x["split"] == "dev"
    }
    orig = b.load(PREV / "payload/config.json")
    assert b.sha(PREV / "payload/train.json") == orig["files"]["train.json"]
    assert tr == b.load(PREV / "payload/train.json")[128:]
    tok = b.Tokenizer.from_file(str(b.TOK))
    starts = {l: tok.encode(l, add_special_tokens=False).ids[0] for l in b.LABELS}
    assert len(set(starts.values())) == 4
    for r in tr:
        k = r["fields"].index("diagnosis")
        seq = [u for u, v in zip(r["tokens"], r["mask"], strict=True) if v == k]
        lab = pool[r["i"]]["diagnosis"]
        assert seq == tok.encode(lab, add_special_tokens=False).ids
        assert r["task"] == "official" and r["weights"]["diagnosis"] == 0.39
    return ids, tr, starts


def pack(out, mode):
    ids, tr, starts = panel()
    short = mode == "short"
    assert mode in ("short", "plain")
    if not short:
        assert b.load(ROOT / "accept01/check.json")["passed"]
        assert b.load(ROOT / "smokeread01/check.json")["n"] == 2
    train = tr[:4] if short else tr
    payload = out / "payload"
    payload.mkdir()
    b.save(
        out / "samples.json",
        dict(
            keys=ids["fit"][: len(train)],
            i=[r["i"] for r in train],
            source=b.sha(D / "train.json"),
            reference=b.sha(PREV / "payload/train.json"),
            mode=mode,
        ),
    )
    b.save(payload / "train.json", train)
    b.save(payload / "test.json", [])
    shutil.copy(b.PIN, payload / "pin.json")
    shutil.copy(Path(b.__file__).with_name("worker.py"), payload)
    compile((payload / "worker.py").read_text("utf8"), "worker.py", "exec")
    cfg = dict(
        mode=mode,
        seed=42,
        lr=6e-5,
        accum=4,
        short=short,
        before=False,
        resume=None,
        checkpoint=4,
        trace_labels=starts,
        files={p.name: b.sha(p) for p in payload.iterdir()},
    )
    old = b.load(PREV / "payload/config.json")
    assert all(cfg[k] == old[k] for k in ("lr", "accum", "seed"))
    assert cfg["files"]["pin.json"] == old["files"]["pin.json"]
    if not short:
        ref = b.load(ROOT / "accept04/check.json")
        assert (
            ref["passed"]
            and cfg["files"]["worker.py"]
            == b.load(ROOT / ref["source"] / "payload/config.json")["files"][
                "worker.py"
            ]
        )
        assert (
            cfg["files"]["train.json"]
            == b.load(ROOT / "plain01/payload/config.json")["files"]["train.json"]
        )
        if os.environ.get("DIAG_RESTART"):
            restart = Path(os.environ["DIAG_RESTART"])
            assert (
                restart.is_file() and b.sha(restart) == os.environ["DIAG_RESTART_SHA"]
            )
            shutil.copy(restart, payload / "restart.pt")
            cfg["restart"] = "restart.pt"
            cfg["files"]["restart.pt"] = b.sha(restart)
    b.save(payload / "config.json", cfg)
    return payload


def main():
    tag, mode, *extra = sys.argv[1:]
    out = ROOT / tag
    out.mkdir(parents=True)
    shutil.copy(__file__, out)
    try:
        job.ROOT = ROOT
        p = pack(out, mode)
        if "local" not in extra:
            remote(out, p, "short" if mode == "short" else "full")
        (out / "status").write_text("prepared" if "local" in extra else "complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise


if __name__ == "__main__":
    main()
