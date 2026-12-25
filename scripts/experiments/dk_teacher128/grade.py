"""Development Content only. One process, append-only request accounting."""

import msvcrt
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import patch

from ..opd_evolution_research import content_deck as deck
from ..opd_evolution_research.adaptive.policy import KEYS
from . import ARMS, R, dump, hidden, lines, load, read, rows, sha
from .teacher import campus_connection, service

D = R / "content"
C = D / "calls"


def bind(arm, sc, refs, *, job=None, directory=D, loader=load):
    job = job or R / (arm + "01")
    p = job / "result/responses.jsonl"
    assert sha(p) == read(job / "verified.json")["sha"]
    a = rows(p)
    _, d = loader()
    assert [x["id"] for x in a] == [x["id"] for x in d]
    ref = {r["_key"]: r for r in refs}
    assert len(a) == len(ref) == 140
    res = []
    for i, x in enumerate(a):
        gold = sc._norm_text(ref[x["id"]]["content"])
        pred = sc._norm_text(x["content"])
        res.append(
            dict(
                id=x["id"],
                arm=arm,
                slot=f"{arm}_{i:03}",
                pred=pred,
                gold=gold,
                key=deck.bind(sc, pred, gold),
            )
        )
    target = directory / (arm + ".jsonl")
    if not target.exists():
        lines(target, res)
    assert res == rows(target)
    return res


def budget(folder=C):
    claims = list(folder.glob("*.claim"))
    slots = {p.stem.split(".")[0] for p in claims}
    return len(claims), len(claims) - len(slots)


def last(j, folder=C):
    paths = sorted(folder.glob(j["slot"] + ".*.score"))
    return read(paths[-1]) if paths else {}


def execute(directory, cap, retries, batches):
    """Keep a single append-only ledger for all arms in one experiment."""
    hidden()
    D = directory
    C = D / "calls"
    C.mkdir(exist_ok=True, parents=True)
    lockfile = (D / "monitor.lock").open("a+b")
    msvcrt.locking(lockfile.fileno(), msvcrt.LK_NBLCK, 1)
    sc, refs = deck.source()
    api, g = service()
    cfg = dict(
        commit=deck.UPSTREAM,
        sha=deck.GRADER,
        helper=deck.HELPER,
        gold=deck.REFERENCE,
        model=g.model,
        url=g.url,
        temperature=0,
        max_tokens=2500,
        authorized=cap,
        extra_cap=retries,
    )
    if not (D / "config.json").exists():
        dump(D / "config.json", cfg)
    assert read(D / "config.json") == cfg
    local = threading.local()
    lock = threading.Lock()
    at = 0

    def create(**kw):
        nonlocal at
        j = local.job
        tag = local.tag
        assert (
            deck.digest(kw["messages"]) == j["key"]
            and kw["model"] == g.model
            and kw["temperature"] == 0
        )
        kw["max_tokens"] = kw.pop("max_completion_tokens")
        assert kw["max_tokens"] == 2500
        with lock:
            time.sleep(max(0, at - time.monotonic()))
            total, extra = budget(C)
            if total >= cap or (local.attempt > 0 and extra >= retries):
                raise RuntimeError("cap")
            dump(
                C / (tag + ".claim"),
                dict(
                    key=j["key"],
                    start=time.time(),
                    model=g.model,
                    slot=j["slot"],
                    seq=total + 1,
                ),
            )
            at = time.monotonic() + 2.22
        try:
            response = api.chat.completions.create(
                **kw, extra_body={"thinking": {"type": "disabled"}}
            )
            dump(C / (tag + ".json"), response.model_dump(mode="json"))
            assert response.model == g.model
            return response
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 429:
                with lock:
                    at = max(at, time.monotonic() + 40)
            dump(C / (tag + ".error"), dict(error=type(exc).__name__, status=status))
            raise RuntimeError("transport " + type(exc).__name__) from None

    def invoke(j):
        if last(j, C).get("scores") is not None:
            return
        local.job = j
        local.attempt = len(list(C.glob(j["slot"] + ".*.claim")))
        local.tag = j["slot"] + f".{local.attempt:02}"
        if local.attempt and budget(C)[1] >= retries:
            return
        try:
            scores, reason, error = sc._grade_content_with_gpt(
                sc.GradeConfig(g.model, 0, 2500, 1, False), j["pred"], j["gold"]
            )
        except Exception as e:
            scores, reason, error = None, None, type(e).__name__
        assert scores is None or set(scores) == set(KEYS)
        if not (C / (local.tag + ".claim")).exists() and j["key"] is not None:
            assert budget(C)[1] >= retries or budget(C)[0] >= cap
            return
        dump(
            C / (local.tag + ".score"),
            dict(
                slot=j["slot"], key=j["key"], scores=scores, reason=reason, error=error
            ),
        )
        print(j["slot"], scores, flush=True)

    shim = NS(chat=NS(completions=NS(create=create)))
    with (
        campus_connection(),
        patch.object(
            sys.modules["openai_helper"], "_get_openai_client", lambda *a, **kw: shim
        ),
        ThreadPoolExecutor(5) as pool,
    ):
        for arm, jobs in batches(sc, refs):
            for retry in range(3):
                todo = [j for j in jobs if last(j, C).get("scores") is None]
                if not todo:
                    break
                for i in range(0, len(todo), 20):
                    list(pool.map(invoke, todo[i : i + 20]))
                    assert not any(
                        read(p)["status"] in (401, 403) for p in C.glob("*.error")
                    )
                if retry == 0 and any(not last(j, C).get("scores") for j in jobs):
                    time.sleep(20)
            print(
                "completed",
                arm,
                budget(C),
                sum(bool(last(j, C).get("scores")) for j in jobs),
            )
    print("done", budget(C))


def main():
    def batches(sc, refs):
        for arm in ARMS:
            while (
                not (R / (arm + "01/verified.json")).exists()
                or not (R / "review/127.claim").exists()
            ):
                time.sleep(15)
            yield arm, bind(arm, sc, refs)

    execute(D, 600, 40, batches)


if __name__ == "__main__":
    main()
