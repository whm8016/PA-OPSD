"""One locked ledger for replay and old IC costs. Grade each completed arm only once."""

import sys, time, threading, msvcrt, random
from concurrent.futures import ThreadPoolExecutor
from . import R, P, ORDER, hidden, read, dump, sha, plan
from .stage import stage, prepare, MODEL, URL, digest, messages
from ..dk_teacher128.grade import execute, last, budget
from ..dk_teacher128.teacher import service, campus_connection
from ..instructional_correctness.judge import parse

D = R / "grades"
CAP = 1500


def count():
    prior = len(list(P.glob("ic*/*.claim"))) + len(
        list((P / "official/calls").glob("*.claim"))
    )
    assert prior == 983
    return prior + len(list(D.rglob("*.claim")))


def invoke_ic(dest, jobs, attempt, allow):
    out = dest / ("ic%02d" % attempt)
    out.mkdir(exist_ok=True)
    valid = {f.stem for f in D.glob("*/ic*/*.ok")}
    claimed = {f.stem for f in out.glob("*.claim")}
    todo = [j for j in jobs if j["uid"] not in valid | claimed]
    random.Random(42).shuffle(todo)
    todo = todo[: min(allow, CAP - count())] if count() < CAP else []
    if not todo:
        return
    lock = threading.Lock()
    at = 0
    errors = 0
    stop = False
    api, g = service()
    assert api.max_retries == 0 and g.model == MODEL and g.url.rstrip("/") == URL

    def call(j):
        nonlocal at, errors, stop
        k = j["uid"]
        msg = messages(j["data"])
        assert digest(msg) == k
        with lock:
            if stop:
                return
            time.sleep(max(0, at - time.monotonic()))
            seq = count() + 1
            if seq > CAP:
                return
            dump(
                out / (k + ".claim"),
                dict(seq=seq, start=time.time(), key=k, model=MODEL),
            )
            at = time.monotonic() + 1.1
        try:
            reply = api.chat.completions.create(
                model=MODEL,
                messages=msg,
                temperature=0,
                max_tokens=12288,
                timeout=480,
                extra_body={"thinking": {"type": "disabled"}},
                response_format={"type": "json_object"},
            )
            dump(out / (k + ".json"), reply.model_dump(mode="json"))
            assert reply.model == MODEL
            if reply.choices[0].finish_reason != "stop":
                raise OverflowError("incomplete")
            dump(out / (k + ".ok"), parse(reply.choices[0].message.content))
        except Exception as e:
            status = getattr(e, "status_code", None)
            dump(out / (k + ".error"), dict(kind=type(e).__name__, status=status))
            with lock:
                errors += 1
                if status == 429:
                    at = time.monotonic() + 65
                if status in (400, 401, 403, 404, 502, 503) or errors >= 6:
                    stop = True
        print("IC", dest.name, seq, errors)

    with api, campus_connection(), ThreadPoolExecutor(10) as pool:
        list(pool.map(call, todo))
    if stop:
        raise RuntimeError("inspect network or model before retrying")


def grade(arm, jobs):
    dest = D / arm
    content = dest / ("official02" if arm == "demo" else "official")
    extra = 12 if arm in ("demo", "ce") else 6
    if arm == "demo":
        previous = dest / "official/calls"
        assert len(list(previous.glob("*.claim"))) == 14
        assert all(read(f)["status"] == 502 for f in previous.glob("*.error"))
        assert not any(last(j, previous).get("scores") for j in jobs["official"])
    cap = len(jobs["official"]) + extra
    used = budget(content / "calls")[0]
    if used > cap or count() + cap - used > CAP:
        raise RuntimeError("insufficient allowance")

    def batches(sc, refs):
        items = [
            j
            for j in jobs["official"]
            if last(j, content / "calls").get("scores") is None
        ]
        if not items:
            return
        if arm in ("demo", "ce"):
            yield arm, items[:1]
            if not last(items[0], content / "calls").get("scores"):
                raise RuntimeError("gateway probe failed")
            for i in range(1, len(items), 5):
                batch = items[i : i + 5]
                yield arm, batch
                if not any(last(j, content / "calls").get("scores") for j in batch):
                    raise RuntimeError("gateway unavailable")
        else:
            yield arm, items

    execute(content, cap, extra, batches)
    assert count() <= CAP
    for attempt in (1, 2):
        invoke_ic(dest, jobs["ic"], attempt, len(jobs["ic"]) if attempt == 1 else 7)
    print(
        "completed",
        arm,
        count(),
        sum(
            last(j, content / "calls").get("scores") is not None
            for j in jobs["official"]
        ),
        len(list(dest.glob("ic*/*.ok"))),
    )


def run(tag):
    hidden()
    assert tag == "full02" and read(R / "plan.json") == plan()
    assert all(not r["drift"] for r in read(R / "short02/verified.json").values())
    assert read(R / tag / "payload/bind.json")["batch"] == plan()["batch"]
    D.mkdir(exist_ok=True)
    with (R / "grading.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        old = prepare()
        cfg = dict(
            cap=CAP,
            prior=983,
            tag=tag,
            plan=sha(R / "plan.json"),
            model=MODEL,
            endpoint=URL,
            temperature=0,
            ic_max_tokens=12288,
            thinking="disabled",
            official_max_tokens=2500,
            seed=42,
        )
        if not (D / "config.json").exists():
            dump(D / "config.json", cfg)
        assert cfg == read(D / "config.json")
        print("ledger", count(), cfg)
        for arm in ORDER:
            jobs = stage(R / tag, D / arm, arm, old)
            assert all(x["prefix"] for x in jobs["panel"]), (
                "inspect unexpected prefix change"
            )
            grade(arm, jobs)
        print("done", count())


if __name__ == "__main__":
    run(*sys.argv[1:])
