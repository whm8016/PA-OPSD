"""One budget, a single attempt per unique official request; no edits to the judge."""

import sys, ctypes, time, subprocess, threading, json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import patch
from collections import Counter
import httpx
from openai import OpenAI
from .panel import root, raw, read, sha, dump, obj, src, diagnosis
from ...opd_evolution_research.adaptive.review import (
    deck,
    verify_provider,
    campus_connection,
)
from ...opd_evolution_research.adaptive.policy import KEYS

assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
tag, planname, job, auth = sys.argv[1:]
plan = root / planname
gpu = root / job
deadline = time.monotonic() + 1200
while not (gpu / "verified.json").exists():
    assert time.monotonic() < deadline
    time.sleep(2)
out = root / "content"
out.mkdir(exist_ok=True)
calls = out / "calls"
calls.mkdir(exist_ok=True)
a = obj(plan / "plan.json")
v = obj(gpu / "verified.json")
assert obj(root / "authorization.json")["plan"] == sha(plan / "plan.json")
from .audit import check

assert check(plan) == obj(root / ("audit" + planname.removeprefix("plan") + ".json"))
assert (
    auth == "bupt-224-" + sha(plan / "plan.json")
    and a["cap"] == 224
    and v["plan"] == sha(plan / "plan.json")
)
assert (
    sha(gpu / "result/responses.jsonl") == v["sha"]
    and v["updates"] == 0
    and v["n"] == a["n"]
)
assert sha(src) == a["files"][str(src)] and sha(plan / "cases.jsonl") == a["cases"]
for group, label in [("rows", "diagnosis"), ("smoke", "diagnosis_smoke")]:
    assert diagnosis(plan, a[group]) == obj(gpu / (label + ".json"))
sc, _ = deck.source()
g = verify_provider()
config = dict(
    plan=v["plan"],
    predictions=v["sha"],
    reference=sha(src),
    upstream=deck.UPSTREAM,
    scorer=deck.GRADER,
    helper=deck.HELPER,
    model=g.model,
    url=g.url,
    cap=224,
    max_tokens=2500,
    temperature=0,
    thinking="disabled",
    retries=0,
)
if not (out / "config.json").exists():
    dump(out / "config.json", config)
assert obj(out / "config.json") == config
jobs = {}
for x in read(gpu / "result/responses.jsonl"):
    i = x["i"]
    if i in a["stress"]: continue
    assert i in a["rows"]
    pred = sc._norm_text(x["content"])
    gold = sc._norm_text(json.loads(raw[i - 1]["messages"][-1]["content"])["content"])
    key = deck.bind(sc, pred, gold) or ("empty" + str(i))
    j = jobs.setdefault(key, dict(key=key, pred=pred, gold=gold, slots=[]))
    assert (j["pred"], j["gold"]) == (pred, gold)
    j["slots"].append([i, x["arm"]])
if not (out / "jobs.json").exists():
    dump(out / "jobs.json", jobs)
assert jobs == obj(out / "jobs.json") and len(jobs) <= 224
print("unique requests", len(jobs), flush=True)
orig = subprocess.run


def silent(*a, **kw):
    return orig(*a, **kw, creationflags=subprocess.CREATE_NO_WINDOW)


with patch.object(subprocess, "run", silent):
    token = g.key()
client = httpx.Client(trust_env=False, timeout=120)
api = OpenAI(
    api_key=token, base_url=g.url, max_retries=0, timeout=120, http_client=client
)
del token
lock = threading.Lock()
local = threading.local()
next_time = 0.0


def create(**kwargs):
    global next_time
    k = local.key
    assert (
        deck.digest(kwargs["messages"]) == k
        and kwargs["model"] == g.model
        and kwargs["temperature"] == 0
    )
    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
    assert kwargs["max_tokens"] == 2500
    with lock:
        time.sleep(max(0, next_time - time.monotonic()))
        assert len(list(calls.glob("*.claim"))) < 224
        dump(calls / (k + ".claim"), dict(key=k, start=time.time(), tag=tag))
        next_time = time.monotonic() + 1.8
    try:
        response = api.chat.completions.create(
            **kwargs, extra_body={"thinking": {"type": "disabled"}}
        )
        dump(calls / (k + ".json"), response.model_dump(mode="json"))
        assert response.model == g.model
        return response
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        with lock:
            if status == 429:
                next_time = max(next_time, time.monotonic() + 30)
        dump(calls / (k + ".failed"), dict(error=type(exc).__name__, status=status))
        raise RuntimeError("transport error " + type(exc).__name__) from None


def invoke(k):
    j = jobs[k]
    target = calls / (k + ".score")
    if target.exists():
        return obj(target)["scores"] is not None
    if (calls / (k + ".claim")).exists():
        return False
    local.key = k
    try:
        scores, reason, error = sc._grade_content_with_gpt(
            sc.GradeConfig(g.model, 0, 2500, 1, False), j["pred"], j["gold"]
        )
    except Exception as exc:
        scores, reason, error = None, None, type(exc).__name__
    assert scores is None or set(scores) == set(KEYS)
    dump(
        target, dict(key=k, scores=scores, reason=reason, error=error, slots=j["slots"])
    )
    print(len(list(calls.glob("*.score"))), len(jobs), j["slots"], scores, flush=True)
    return scores is not None


service = NS(chat=NS(completions=NS(create=create)))
with (
    campus_connection(),
    patch.object(
        sys.modules["openai_helper"], "_get_openai_client", lambda *a, **kw: service
    ),
):
    ready = client.head("https://myai.bupt.edu.cn/", timeout=10)
    assert ready.status_code == 200
    pending = [
        k
        for k in jobs
        if not (calls / (k + ".claim")).exists()
        and not (calls / (k + ".score")).exists()
    ]
    if pending:
        assert invoke(pending[0]), (
            "first pending request failed; inspect without retrying"
        )
        with ThreadPoolExecutor(3) as pool:
            for start in range(1, len(pending), 9):
                results = list(pool.map(invoke, pending[start : start + 9]))
                if results.count(False) >= 2:
                    raise RuntimeError("pause before additional spend")
usage = Counter()
for f in calls.glob("*.json"):
    u = obj(f)["usage"]
    usage.update({k: v for k, v in u.items() if type(v) == int})
summary = dict(
    unique=len(jobs),
    calls=len(list(calls.glob("*.claim"))),
    returned=len(list(calls.glob("*.json"))),
    valid=sum(len(obj(f)["slots"]) for f in calls.glob("*.score") if obj(f)["scores"]),
    usage=dict(usage),
)
dump(out / (tag + ".json"), summary)
print(summary)
