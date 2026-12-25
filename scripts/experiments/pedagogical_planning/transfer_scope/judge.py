"""One-shot BUPT differential Memory-only run, frozen 20261219. Dry preparation requires no key."""

import json, sys, random, os, hashlib, time, threading, ctypes, subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import httpx
from openai import OpenAI
from scripts.experiments.longtutor_reeval.judge_provider import PROVIDERS

if not __debug__:
    raise RuntimeError("Assertions required")
root = Path("outputs/pa_opsd")
parent = root / "pedagogical_planning/transfer_scope_20261219_r1"
out = parent / "judge01"
archive = (
    root / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
)
sys.path.insert(0, str((archive / "upstream").resolve()))
import compute_ai_tutor_eval_metrics as official
import openai_helper


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]


def save(p, x):
    with p.open("x", encoding="utf8") as f:
        json.dump(x, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


g = PROVIDERS["bupt"]
assert g.model == "deepseek-v4-flash" and g.url == "https://myai.bupt.edu.cn/llm-gw/v1"
assert (
    sha(Path(official.__file__))
    == "44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a"
)
assert (
    sha(Path(openai_helper.__file__))
    == "8e878d8d2e0a7c26f7a9863cbbc3ae7b5416ded55969d2e5a3b1f65f657878ce"
)
assert (
    sha(archive / "gold.jsonl")
    == "9bcc08c3085372c139f58184d79e2d440e9f62220df8ff5393edbf1e39151e50"
)
commit = load(archive / "manifest.json")["upstream_commit"]
assert commit == "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
source = parent / "meval01/all.jsonl"
assert sha(source) == "107fa14b701127924096d7ba9aab16d826b330c30dbdcd8bd1d27717fbdec84b"
gold = {r["_key"]: r["memory"] for r in rows(archive / "gold.jsonl")}
cfg = official.GradeConfig(g.model, 0, 2500, 1, False)
dev = [r for r in rows(source) if r["split"] == "dev"]
assert len(dev) == len({(r["id"], r["index"]) for r in dev}) == 420 and set(gold) == {
    r["id"] for r in dev
}
plan = []
for r in dev:
    k = r["index"]
    item = gold[r["id"]][k]
    assert (r["q"], r["gold"]) == (item["query"], item["answer"])
    if not r["changed"]:
        continue
    normal = official._extract_memory_items({"memory": gold[r["id"]]})[k]
    for j, arm in enumerate(["base", "candidate"]):
        pred = official._norm_text(r[arm])
        exact = official._exact_match_memory(normal, {"answer": pred})
        assert exact == r["exact"][j]
        if not pred:
            assert (
                official._judge_match_with_gpt(
                    cfg,
                    task="memory:" + official.MEM_TYPES[k],
                    query=normal["query"],
                    gold_answer=normal["answer"],
                    pred_answer=pred,
                )
                is False
            )
        plan.append(
            dict(
                id=r["id"],
                index=k,
                arm=arm,
                exact=exact,
                q=normal["query"],
                gold=normal["answer"],
                answer=pred,
            )
        )
tasks = [p for p in plan if not p["exact"] and p["answer"]]
random.Random(42).shuffle(tasks)
assert len(plan) == 234 and len(tasks) == 174
local = threading.local()
lock = threading.Lock()
stop = threading.Event()
wake = 0.0
api = None


def create(**kw):
    global wake
    local.count += 1
    assert local.count == 1 and kw["model"] == g.model and kw["temperature"] == 0
    assert kw["max_completion_tokens"] == 2500 and kw["response_format"] == {
        "type": "json_object"
    }
    assert kw["messages"][-1]["content"].startswith("TASK:memory:")
    if api is None:
        return NS(choices=[NS(message=NS(content='{"match":true}'))])
    i = local.slot
    assert 1 <= i <= 175 and tasks[i - 1] == local.entry
    file = out / "attempts" / f"{i:03}"
    with lock:
        time.sleep(max(0, wake - time.monotonic()))
        if stop.is_set():
            raise ValueError("stopped")
        save(file.with_suffix(".claim"), dict(slot=i, time=time.time()))
        wake = time.monotonic() + 2.0
    try:
        kw["max_tokens"] = kw.pop("max_completion_tokens")
        res = api.chat.completions.create(
            **kw, extra_body={"thinking": {"type": "disabled"}}
        )
        save(file.with_suffix(".json"), res.model_dump(mode="json"))
        if res.model != g.model:
            stop.set()
            raise ValueError("model")
        return res
    except Exception as e:
        code = getattr(e, "status_code", None)
        if code in (401, 403):
            stop.set()
        if code == 429:
            with lock:
                wake = max(wake, time.monotonic() + 60)
        save(file.with_suffix(".failed"), dict(status=code, error=type(e).__name__))
        raise RuntimeError("transport failed") from None


openai_helper._get_openai_client = lambda *_: NS(chat=NS(completions=NS(create=create)))


def call(i):
    local.slot = i
    local.count = 0
    local.entry = t = tasks[i - 1]
    try:
        ok = official._judge_match_with_gpt(
            cfg,
            task="memory:" + official.MEM_TYPES[t["index"]],
            query=t["q"],
            gold_answer=t["gold"],
            pred_answer=t["answer"],
        )
        assert type(ok) is bool and local.count == 1
    except Exception:
        if api is None:
            raise
        ok = None
    if api is not None:
        save(out / "attempts" / f"{i:03}.score", dict(slot=i, ok=ok, **t))
    return ok


def main(mode):
    global api
    settings = dict(
        model=g.model,
        url=g.url,
        commit=commit,
        upstream=sha(Path(official.__file__)),
        code=sha(Path(__file__)),
        source=sha(source),
        limit=175,
        scope="dev changed memory only",
        retries=0,
        workers=3,
        interval=2.0,
        temperature=0,
        thinking="disabled",
        max_tokens=2500,
        seed=42,
    )
    assert all(call(i) is True for i in range(1, 175))
    if mode == "prepare":
        out.mkdir(exist_ok=False)
        (out / "attempts").mkdir()
        save(out / "config.json", settings)
        save(out / "plan.json", plan)
        save(out / "tasks.json", tasks)
        save(
            out / "authorization.json",
            dict(
                approved="授权开发集，最多 175 次",
                scope="Memory only, 117 changed pairs, 59 exact, no retry",
            ),
        )
        print("174 offline official prompt replays passed, 1 empty. HTTP 0")
        return
    assert (
        mode == "send"
        and settings == load(out / "config.json")
        and tasks == load(out / "tasks.json")
        and plan == load(out / "plan.json")
    )
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert not any((out / "attempts").iterdir())
    save(out / "started.json", dict(pid=os.getpid(), time=time.time()))
    sp = subprocess.run
    with patch(
        "subprocess.run",
        lambda *a, **kw: sp(*a, **kw, creationflags=subprocess.CREATE_NO_WINDOW),
    ):
        key = g.key()
    api = OpenAI(
        api_key=key,
        base_url=g.url,
        max_retries=0,
        timeout=75,
        http_client=httpx.Client(timeout=75, follow_redirects=False, trust_env=False),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(1, 175, 6):
            if stop.is_set():
                break
            z = list(pool.map(call, range(i, min(i + 6, 175))))
            print(i + len(z) - 1, "missing", z.count(None), flush=True)
            if all(v is None for v in z):
                break
    save(
        out / "done.json",
        dict(attempts=len(list((out / "attempts").glob("*.claim"))), time=time.time()),
    )


if __name__ == "__main__":
    main(sys.argv[1])
