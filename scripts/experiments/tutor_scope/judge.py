"""Closed research batch. Retained solely for auditing its partial receipts."""
raise SystemExit("This interrupted batch is closed. No more requests.")

import sys, subprocess, ctypes, json, time, tempfile, threading, re
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from ..tutor_handoff.pack import ROOT, load, dump, rows, digest, write

if __name__ != "__main__" or not __debug__:
    raise RuntimeError("use module entry with assertions")
if sys.argv[1] == "hidden":
    sys.exit(
        subprocess.run(
            [sys.executable, "-X", "utf8", "-u", "-m", __spec__.name, *sys.argv[2:]],
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).returncode
    )
import msvcrt

assert not ctypes.windll.kernel32.GetConsoleWindow()
stage = sys.argv[1]
assert re.fullmatch("(pilot|official|retry)[0-9]{2}", stage)
root = ROOT / "tutor_scope_20261216_r1"
prep = root / "prep01"
auth = load(root / "authorization.json")
assert (
    digest(prep / "manifest.json")
    == auth["manifest"]
    == "fe3d27ebdc59a29a36f586e56388e877d4c240435eab3930857b1c93b54e5653"
)
assert auth["cap"] == 140
for f, h in load(prep / "manifest.json")["hashes"].items():
    assert digest(Path(f)) == h
base = root / "content"
slots = base / "slots"
slots.mkdir(parents=True, exist_ok=True)
guard = (base / "lock").open("a+b")
guard.seek(0)
msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
out = base / stage
out.mkdir()
tasks = {x["hash"]: x for x in rows(prep / "texts.jsonl") if x["score"] is None}
assert len(tasks) == 129
done = {s["hash"] for f in base.glob("*/scores.jsonl") for s in rows(f)}
used = {load(f)["hash"] for f in slots.glob("*.json")}
assert done <= used <= tasks.keys()
if stage.startswith("pilot"):
    assert not done
    todo = [x for h, x in tasks.items() if h not in used][:1]
elif stage.startswith("official"):
    assert done
    todo = [x for h, x in tasks.items() if h not in used]
else:
    assert used == tasks.keys()
    todo = [x for h, x in tasks.items() if h not in done]
todo = todo[: 140 - len(list(slots.glob("*.json")))]
assert todo
write(out / "todo.jsonl", todo)
from scripts.experiments.longtutor_reeval.judge_provider import PROVIDERS
from openai.types.chat import ChatCompletion

bundle = ROOT / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
sys.path.insert(0, str(bundle / "upstream"))
import compute_ai_tutor_eval_metrics as grader, openai_helper

g = PROVIDERS["bupt"]
cfg0 = load(prep / "config.json")
assert g.model == cfg0["judge"] and g.url == cfg0["endpoint"]
dump(
    out / "config.json",
    dict(
        **cfg0,
        hidden=True,
        script=digest(Path(__file__)),
        approval=digest(root / "authorization.json"),
        phase=stage,
    ),
)
cfg = grader.GradeConfig(g.model, 0, 2500, 1, False)
gold = {v["_key"]: v["content"] for v in rows(bundle / "gold.jsonl")}
key = g.key()
assert key and not any(c in key for c in '\r\n"\\')
lock = threading.Lock()
pace = threading.Lock()
local = threading.local()
next_send = 0.0


def append(name, **details):
    with lock, (out / (name + ".jsonl")).open("a", encoding="utf8") as w:
        print(
            json.dumps({**local.tag, **details}, ensure_ascii=False), file=w, flush=True
        )


def metered(**kwargs):
    global next_send
    assert "slot" not in local.tag
    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
    assert (
        kwargs["model"] == g.model
        and kwargs["max_tokens"] == 2500
        and kwargs["temperature"] == 0
    )
    kwargs["thinking"] = {"type": "disabled"}
    with tempfile.NamedTemporaryFile(dir=out, delete=False, suffix=".request") as f:
        f.write(json.dumps(kwargs, ensure_ascii=False).encode("utf8"))
    status = None
    try:
        with pace:
            time.sleep(max(0, next_send - time.monotonic()))
            n = next(j for j in range(1, 141) if not (slots / f"{j:03}.json").exists())
            local.tag["slot"] = n
            dump(
                slots / f"{n:03}.json",
                dict(
                    **local.tag,
                    stage=stage,
                    time=time.time(),
                    payload=digest(Path(f.name)),
                ),
            )
            next_send = time.monotonic() + 6.1
        run = subprocess.run(
            [
                "curl.exe",
                "-q",
                "-sS",
                "--max-time",
                "75",
                "--config",
                "-",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@" + f.name,
                "-w",
                "\n%{http_code}",
                g.url + "/chat/completions",
            ],
            input=('header = "Authorization: Bearer ' + key + '"\n').encode(),
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if run.returncode:
            raise RuntimeError("transport")
        body, code = run.stdout.rsplit(b"\n", 1)
        status = int(code)
        if status == 429:
            with pace:
                next_send = max(next_send, time.monotonic() + 60)
        if status != 200:
            raise RuntimeError("HTTP")
        ans = ChatCompletion.model_validate_json(body)
    except Exception as e:
        append("calls", error=type(e).__name__, status=status)
        raise RuntimeError("transport error") from None
    finally:
        Path(f.name).unlink(missing_ok=True)
    append(
        "calls",
        status=status,
        model=ans.model,
        response_id=ans.id,
        usage=ans.usage.model_dump() if ans.usage else None,
        raw=ans.choices[0].message.content,
    )
    if ans.model != g.model:
        raise ValueError("wrong model")
    return ans


client = SimpleNamespace(
    chat=SimpleNamespace(completions=SimpleNamespace(create=metered))
)
openai_helper._get_openai_client = lambda *_: client


def grade(x):
    local.tag = {k: x[k] for k in ["i", "id", "hash"]}
    try:
        score, reason, err = grader._grade_content_with_gpt(
            cfg, grader._norm_text(x["content"]), grader._norm_text(gold[x["id"]])
        )
        if err or score is None:
            raise ValueError("invalid")
        append("scores", score=score, reason=reason)
        return True
    except Exception as e:
        append("failures", error=type(e).__name__)
        return False


print(stage, len(todo), "hidden", flush=True)
count = 0
with ThreadPoolExecutor(2) as pool:
    for i, ok in enumerate(pool.map(grade, todo), 1):
        count += ok
        print(time.strftime("%H:%M:%S"), i, count, flush=True)
dump(
    out / "status.json",
    dict(planned=len(todo), success=count, slots=len(list(slots.glob("*.json")))),
)
