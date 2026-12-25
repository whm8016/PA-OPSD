"""Immutable per-attempt BUPT requests. Only resume identical jobs."""
import argparse
import ctypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from ..dk_teacher128.teacher import campus_connection, service
from ..reliable128.requests import read_stream
from . import critic

ROOT = Path("outputs/pa_opsd/factedu_20261222_r1")
MODEL = "deepseek-v4-flash"
URL = "https://myai.bupt.edu.cn/llm-gw/v1"
CAP = 544
WORKERS = 16
INTERVAL = 2.4


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("x", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    temp.rename(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows():
    path = ROOT / "rows.json"
    if sha(path) != read(ROOT / "inputs.json")["sha"]:
        raise ValueError("evidence changed")
    return read(path)


def result(stage, i):
    if stage == "verify" and (ROOT / "groups.json").exists():
        for first, second in read(ROOT / "groups.json"):
            if i in (first, second):
                return result("duo", first)[str(i)]
    return read(ROOT / stage / f"{i:03d}.json")["data"]


def stage_rows(stage, rows):
    if stage not in ("duo", "verify") or not (ROOT / "groups.json").exists():
        return rows
    index = {row["i"]: row for row in rows}
    pairs = read(ROOT / "groups.json")
    paired = [i for group in pairs for i in group]
    if len(set(paired)) != len(paired) or not set(paired) <= set(index):
        raise ValueError("bad group membership")
    if stage == "verify":
        return [row for row in rows if row["i"] not in paired]
    return [{"i": a, "members": [index[a], index[b]]} for a, b in pairs]


def ready_rows(stage, rows):
    dependency = {"rewrite": "original", "verify": "rewrite", "duo": "rewrite"}.get(stage)
    if not dependency:
        return rows
    return [r for r in rows if all(
        (ROOT / dependency / f"{m['i']:03d}.json").exists() for m in r.get("members", [r]))]


def freeze():
    """Pin all automatic candidates before opening the reference pack."""
    rows = load_rows()
    pins = {str(row["i"]): sha(ROOT / "rewrite" / f"{row['i']:03d}.json") for row in rows}
    path = ROOT / "frozen.json"
    if not path.exists():
        save(path, pins)
    if read(path) != pins:
        raise ValueError("candidate changed")


def assemble(stage, rows):
    if stage == "original":
        for row in rows:
            yield row, critic.critique(row, row), critic.read_graph
    elif stage == "rewrite":
        from .rewrite import prepare, parse
        for row in rows:
            graph = result("original", row["i"])
            yield row, prepare(row, graph), parse
    elif stage == "verify":
        for row in rows:
            pair = result("rewrite", row["i"])
            yield row, critic.critique(row, pair), critic.read_graph
    elif stage == "duo":
        from . import duo
        for group in rows:
            candidates = {m["i"]: result("rewrite", m["i"]) for m in group["members"]}
            yield group, duo.prepare(group, candidates), duo.parse
    elif stage == "blind":
        from . import blind
        refs = blind.load_refs(rows)
        for row in rows:
            pair = result("rewrite", row["i"])
            ref = refs[row["i"]]
            def parse(r, raw, pair=pair, ref=ref):
                return blind.parse(r, pair, ref, raw)
            yield row, blind.messages(row, pair, ref), parse
    else:
        raise ValueError(stage)


def claim_slot():
    # Several stages can now overlap, so reserve a unique global slot before sending.
    slots = ROOT / "slots"
    slots.mkdir(exist_ok=True)
    for number in range(len(list(ROOT.glob("calls/*/*.claim"))) + 1, CAP + 1):
        try:
            (slots / str(number)).touch(exist_ok=False)
            return number
        except FileExistsError:
            continue
    raise RuntimeError("task budget exhausted")


def run(stage, work):
    if ctypes.windll.kernel32.GetConsoleWindow() or not __debug__:
        raise RuntimeError("hidden, non-optimized process required")
    lockfile = (ROOT / ("calls.lock" if stage == "original" else stage + ".lock")).open("a+b")
    msvcrt.locking(lockfile.fileno(), msvcrt.LK_NBLCK, 1)
    rows = stage_rows(stage, load_rows())
    if stage == "blind":
        freeze()
    ready = ready_rows(stage, rows)
    jobs = list(assemble(stage, ready))
    out = ROOT / stage
    out.mkdir(exist_ok=True)
    prompts = [{"i": row["i"], "messages": msg} for row, msg, _ in jobs]
    frozen = (work if len(ready) < len(rows) else out) / "prompts.json"
    if not frozen.exists():
        save(frozen, prompts)
    if read(frozen) != prompts:
        raise ValueError("prompt changed")
    client, cfg = service()
    if client.max_retries or cfg.model != MODEL or cfg.url.rstrip("/") != URL:
        raise ValueError("provider")
    client = client.with_options(timeout=600)
    count = len(list(ROOT.glob("calls/*/*.claim")))
    workers = int(os.getenv("FACTEDU_WORKERS", WORKERS))
    limit = {"rewrite": 8192, "blind": 32768}.get(stage, 16384)
    save(work / "config.json", dict(model=MODEL, url=URL, cap=CAP, prompt_sha=sha(frozen),
         panel=[r["i"] for r in rows],
         overlap=True, input_sha=sha(ROOT / "rows.json"), time=time.time(), workers=workers,
         interval=INTERVAL, retries=0, console=False,
         sources={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}))
    mutex = threading.Lock()
    stop = threading.Event()
    next_time = 0
    failures = 0

    def call(job):
        nonlocal count, next_time, failures
        row, msg, parser = job
        name = f"{row['i']:03d}"
        dest = out / (name + ".json")
        past = len(list(ROOT.glob(f"calls/{stage}_*/{name}_*.claim")))
        if dest.exists() or past >= (7 if stage == "blind" else 4):
            return
        params = dict(model=MODEL, messages=msg, temperature=0, max_tokens=limit,
                      reasoning_effort="none", stream=True, stream_options={"include_usage": True},
                      extra_body={"thinking": {"type": "disabled"}},
                      response_format={"type": "json_object"})
        with mutex:
            if stop.is_set() or count >= CAP or (ROOT / "pause").exists():
                return
            time.sleep(max(0, next_time - time.monotonic()))
            attempt = work / f"{name}_{past + 1}"
            claim_slot()
            save(attempt.with_suffix(".claim"), dict(i=row["i"], start=time.time(), **params))
            count += 1
            next_time = time.monotonic() + INTERVAL
        try:
            with client.chat.completions.create(**params) as stream:
                response = read_stream(stream, MODEL)
            save(attempt.with_suffix(".response"), response)
            choice = response["choices"][0]
            if choice["finish_reason"] != "stop" or not choice["message"]["content"]:
                raise ValueError("incomplete")
            data = parser(row, choice["message"]["content"])
            save(dest, dict(i=row["i"], attempt=str(attempt.relative_to(ROOT)), data=data))
            print(name, "ok", response["usage"].get("total_tokens"))
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            save(attempt.with_suffix(".error"), dict(status=status, error=type(exc).__name__, at=time.time()))
            print(name, "failed", type(exc).__name__, status)
            with mutex:
                failures += 1
                if status in (400, 401, 402, 403) or failures >= 12:
                    stop.set()
                elif status == 429:
                    next_time = time.monotonic() + 45

    def process(job):
        dest = out / f"{job[0]['i']:03d}.json"
        for _ in range(3):
            if dest.exists() or stop.is_set():
                break
            call(job)

    with campus_connection(), ThreadPoolExecutor(workers) as pool:
        list(pool.map(process, jobs))
    missing = [r["i"] for r in rows if not (out / f"{r['i']:03d}.json").exists()]
    save(work / "exit.json", dict(at=time.time(), claimed=count, missing=missing))
    print("claimed", count, "missing", missing)
    if missing:
        sys.exit(1)


def start(stage):
    work = ROOT / "calls" / f"{stage}_{time.time_ns()}"
    work.mkdir(parents=True)
    with (work / "run.log").open("xb") as log:
        p = subprocess.Popen([sys.executable, "-u", "-B", "-X", "utf8", "-m",
            __package__ + ".batch", stage, "--worker", str(work)], stdout=log,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    save(work / "start.json", dict(pid=p.pid, at=time.time()))
    print(work, p.pid)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("stage", choices=["original", "rewrite", "verify", "duo", "blind"])
    args.add_argument("--worker", type=Path)
    options = args.parse_args()
    if options.worker:
        run(options.stage, options.worker)
    else:
        start(options.stage)
