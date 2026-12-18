"""Approved dev Content only. One durable slot per job, never retransmit."""

from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys, json, time, threading, random, subprocess as sp, tempfile, ctypes
from concurrent.futures import ThreadPoolExecutor

root = Path("outputs/pa_opsd/preserve_math_20261217_r1").resolve()
sys.path.insert(0, str(root.parents[2]))
from scripts.experiments.study_cards.harness.cross_queue import load, read, sha
from scripts.experiments.longtutor_reeval.judge_provider import PROVIDERS
from openai.types.chat import ChatCompletion

bundle = (
    root.parent
    / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
)
sys.path.insert(0, str(bundle / "upstream"))
import compute_ai_tutor_eval_metrics as grader
import openai_helper

assert __debug__ and sys.argv[1:] in [["--check"], ["--content-237-no-retry"]]
online = sys.argv[1] != "--check"
if online:
    assert (root/"评分约定.md").is_file()
q = root / "model_queue02"
m = load(q / "manifest.json")
pr = m["protocol"]
g = PROVIDERS["bupt"]
assert (
    (pr["judge"], pr["endpoint"])
    == (g.model, g.url)
    == ("deepseek-v4-flash", "https://myai.bupt.edu.cn/llm-gw/v1")
)
assert (
    sha(Path(grader.__file__))
    == pr["scorer"]
    == "44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a"
)
assert (
    sha(Path(openai_helper.__file__))
    == "8e878d8d2e0a7c26f7a9863cbbc3ae7b5416ded55969d2e5a3b1f65f657878ce"
)
assert (
    sha(bundle / "gold.jsonl") == pr["gold"]
    and pr["upstream"] == load(bundle / "manifest.json")["upstream_commit"]
)
assert (
    sha(q / "jobs.jsonl") == m["jobs_hash"]
    and sha(q / "links.jsonl") == m["links_hash"]
)
from .freeze_eval import plan, ARMS as arms
assert arms==["parent16","repair","preserve"]
assert pr["upstream"]=="ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
assert m["builder"]==sha(Path(__file__).with_name("freeze_eval.py"))
from .freeze_eval import paths
assert {k:sha(f) for k,f in zip(arms,paths(m['stage']),strict=True)}==m['binding']
jobs,links,protocol=plan(m["stage"],m["audit"])
assert pr==protocol and m["stage"]=="fit01" and m["batch"]==16
assert (jobs,links)==(read(q/'jobs.jsonl'),read(q/'links.jsonl'))
assert 0 < len(jobs) == m["jobs"] <= 237 and len(links) == len(set(pr["ids"])) == 140
if online:
    auth=load(root/"content_authorization.json")
    assert auth==dict(cap=237,retries=0,queue=sha(q/"manifest.json"),record=sha(root/"评分约定.md"))
assert len({(x["id"], grader._norm_text(x["content"])) for x in jobs}) == len(jobs)
assert all(x["id"] in pr["ids"] and x["arm"] in arms[1:] for x in jobs)
gold = {v["_key"]: grader._norm_text(v["content"]) for v in read(bundle / "gold.jsonl")}
out = root / "model_evaluation"
cfg = grader.GradeConfig(g.model, 0, 2500, 1, False)
local = threading.local()
pace = threading.Lock()
lock = threading.Lock()
next_send = 0
abort = threading.Event()
run = sp.run


def hidden(*a, **kw):
    return run(*a, **kw, creationflags=sp.CREATE_NO_WINDOW)


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def append(file, row):
    with lock, (out / file).open("a", encoding="utf8") as f:
        print(json.dumps(row, ensure_ascii=False), file=f)


def create(**kwargs):
    global next_send
    x = local.job
    assert (
        kwargs["model"] == g.model
        and kwargs["temperature"] == 0
        and kwargs["max_completion_tokens"] == 2500
    )
    system, user = kwargs["messages"]
    assert system["role"] == "system" and system["content"].startswith(
        "You are a strict educational content evaluator."
    )
    assert user == dict(
        role="user",
        content="GOLD:\n"
        + gold[x["id"]]
        + "\n\nMODEL:\n"
        + grader._norm_text(x["content"])
        + "\n",
    )
    if not online:
        return NS(choices=[NS(message=NS(content=local.fixture))])
    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
    kwargs["thinking"] = {"type": "disabled"}
    ident = local.ident
    slot = ident["slot"]
    assert 1 <= slot <= len(jobs) <= 237
    with tempfile.NamedTemporaryFile(
        dir=out, delete=False, suffix=".request"
    ) as payload:
        payload.write(json.dumps(kwargs, ensure_ascii=False).encode("utf8"))
    try:
        with pace:
            time.sleep(max(0, next_send - time.monotonic()))
            if abort.is_set():
                raise SystemExit("batch stopped")
            save(out / "attempts" / f"{slot:03d}.json", dict(**ident, sent=time.time()))
            next_send = time.monotonic() + 5.5
        res = hidden(
            [
                "curl.exe",
                "-q",
                "-sS",
                "--retry",
                "0",
                "--max-time",
                "75",
                "--config",
                "-",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@" + payload.name,
                "-w",
                "\n%{http_code}",
                g.url + "/chat/completions",
            ],
            input=('header = "Authorization: Bearer ' + key + '"\n').encode(),
            capture_output=True,
            check=False,
        )
        if res.returncode:
            append("calls.jsonl", dict(**ident, transport=res.returncode))
            raise ValueError("transport")
        body, status = res.stdout.rsplit(b"\n", 1)
        if status != b"200":
            append("calls.jsonl", dict(**ident, status=int(status)))
            if status == b"429":
                with pace:
                    next_send = max(next_send, time.monotonic() + 63)
            if status in (b"401", b"403"):
                abort.set()
                raise SystemExit("gateway refused")
            raise ValueError("gateway")
        answer = ChatCompletion.model_validate_json(body)
        append(
            "calls.jsonl",
            dict(
                **ident,
                status=200,
                model=answer.model,
                response_id=answer.id,
                usage=answer.usage.model_dump() if answer.usage else None,
                raw=answer.choices[0].message.content,
            ),
        )
        if answer.model != g.model:
            abort.set()
            raise SystemExit("wrong model")
        return answer
    finally:
        Path(payload.name).unlink(missing_ok=True)


client = NS(chat=NS(completions=NS(create=create)))
openai_helper._get_openai_client = lambda *_: client


def grade(job):
    slot, row = job
    local.job = row
    ident = local.ident = dict(slot=slot, arm=row["arm"], id=row["id"])
    try:
        scores, reason, err = grader._grade_content_with_gpt(
            cfg, grader._norm_text(row["content"]), gold[row["id"]]
        )
        if err or scores is None:
            raise ValueError("official validation")
        if online:
            append("scores.jsonl", dict(**ident, content_scores=scores, reason=reason))
        return scores
    except (ValueError, RuntimeError, OSError) as exc:
        if not online:
            raise
        append(
            "failures.jsonl",
            dict(
                **ident,
                error=type(exc).__name__,
                message="official validation or transport failed",
            ),
        )
        return None


order = list(enumerate(jobs, 1))
random.Random(42).shuffle(order)
settings = dict(
    protocol=pr,
    script=sha(Path(__file__)),
    queue=sha(q / "manifest.json"),
    order=[i for i, _ in order],
    scope="preserve_math r1 formal repair and preserve, 140 each, original card, dev Content only",
    retries=0,
    cap=237,
    spacing=5.5,
)
if not online:
    for j in order:
        local.fixture = json.dumps(
            dict(
                history_score=1,
                strategy_score=2,
                coherence_score=3,
                comprehension_score=4,
                overall_score=5,
                reason="offline protocol test",
            )
        )
        assert list(grade(j).values()) == [1, 2, 3, 4, 5]
    save(root / "model_checked.json", settings)
    print("official format offline check ok", len(jobs), "zero calls")
    sys.exit()
assert not ctypes.windll.kernel32.GetConsoleWindow()
assert settings == load(root / "model_checked.json")
settings["authorization"]=sha(root/"content_authorization.json")
out.mkdir(exist_ok=True)
(out / "attempts").mkdir(exist_ok=True)
if (out / "config.json").exists():
    assert load(out / "config.json") == settings
else:
    save(out / "config.json", settings)
with patch("subprocess.run", hidden):
    key = g.key()
assert key and not any(c in key for c in '"\r\n\\')
todo = [j for j in order if not (out / "attempts" / f"{j[0]:03d}.json").exists()]
print("pending", len(todo), flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    while todo:
        count = 1 if len(todo) == len(jobs) else 9
        batch = todo[:count]
        todo = todo[count:]
        passed = list(pool.map(grade, batch))
        print(
            "remaining",
            len(todo),
            "passed",
            sum(bool(x) for x in passed),
            "/",
            len(batch),
            flush=True,
        )
        if not any(passed) and len(batch) >= 5:
            raise SystemExit("inspect failed block")
print("done", flush=True)
