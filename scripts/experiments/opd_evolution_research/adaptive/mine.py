"""Rejoin the frozen pilot, replay grades without network, then separately authorize induction."""

import ctypes
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

from ..common import hashstr
from . import bridge, induction, policy, review
from .panel import RUN, dump, inputs, read, rows, sha

OLD = RUN / "cycle_20261219_r2"
PIN = "03cd7890f4b95c3373b6bb6761a95f69f2f5547304fb8cbfa820ae7188cc67d9"
CAP = 9


def panels():
    assert sha(OLD / "plan.json") == PIN
    plan = read(OLD / "plan.json")
    assert (
        sha(OLD / "samples.jsonl") == plan["manifest"]
        and bridge.origin() == plan["origin"]
    )
    data, refs = inputs()
    grouped = defaultdict(list)
    for row in rows(OLD / "samples.jsonl"):
        x = data[row["idx"]]
        assert all(x[k] == v for k, v in row.items() if k != "role")
        grouped[row["role"]].append(induction.enrich(x))
    for k, xs in grouped.items():
        if k.endswith("_confirm"):
            assert all(not x["warm"] and not x["previous_reference"] for x in xs)
        for other, ys in grouped.items():
            if k != other:
                assert not {x["cluster"] for x in xs} & {
                    t for y in ys for t in [y["cluster"], *y["prior"]]
                }
    assert (
        len({x["id"].split("|")[0] for xs in grouped.values() for x in xs})
        == sum(map(len, grouped.values()))
        == 164
    )
    return grouped, refs


def reconstruct():
    grouped, refs = panels()
    archive = OLD / "attempt_20261219_182703_288701"
    cache = {}
    for f in (OLD / "calls_after_tls").glob("*.claim"):
        req = read(f)
        data = read(f.with_suffix(".json"))
        assert (
            req["endpoint"] == review.deck.GATEWAY
            and req["params"]["model"] == data["model"] == review.deck.MODEL
        )
        assert (
            f.stem == review.deck.digest(req["params"]) == data["key"] == req["key"]
            and hashstr(data["raw"]) == data["raw_sha"]
        )
        cache[f.stem] = data["raw"]
    offline = object.__new__(review.Reviewer)
    offline.sc, _ = review.deck.source()
    offline.create = lambda **kw: NS(
        choices=[NS(message=NS(content=cache[review.deck.digest(kw)]))]
    )
    low = 0
    failures = []
    for r in ("r1", "r2"):
        src = grouped[r + "_source"]
        pred, models = bridge.verify(
            OLD / (r + "_source"),
            [policy.pack(x) for x in src],
            {"P": bridge.job(bridge.origin())},
        )
        assert not models
        grades = {}
        for z in rows(archive / (r + "_review") / "source/grades.jsonl"):
            k = (z["arm"], z["idx"])
            assert k not in grades and hashstr(pred[k]) == z["body"]
            assert offline.grade(pred[k], refs[k[1]]) == (
                z["scores"],
                z["reason"],
                z["error"],
            )
            grades[k] = z["scores"]
        assert set(pred) == set(grades) and all(grades.values())
        low += sum(min(v[k] for k in policy.KEYS[:4]) <= 2 for v in grades.values())
        by_id = {x["idx"]: x for x in src}
        for f in policy.failures(src, pred, grades):
            x = by_id[f["idx"]]
            failures.append(
                dict(f, cluster=x["cluster"], topics=x["topics"], family=x["family"])
            )
    assert low == 23 and len(failures) == 13
    return failures


class Scoped(review.Reviewer):
    def ask(self, system, material):
        """Do not let one missing audit turn into a pass or erase other candidates."""
        import json

        from openai import APITimeoutError

        try:
            return super().ask(system, material)
        except (APITimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            if isinstance(exc, RuntimeError) and not str(exc).startswith(
                ("Incomplete provider response", "Unresolved prior request")
            ):
                raise
            if "previous" in material:
                raise
            return {"missing": type(exc).__name__}

    def __init__(self, root, stage, limit, auth):
        if (
            not __debug__
            or os.name != "nt"
            or ctypes.windll.kernel32.GetConsoleWindow()
        ):
            raise RuntimeError("use hidden launcher")
        if auth != f"bupt-{stage}-{limit}-" + sha(root / "plan.json"):
            raise PermissionError("stage authorization mismatch")
        self.cap = limit
        self.path = root / "calls"
        self.path.mkdir(exist_ok=True)
        self.client = None
        self.provider = review.verify_provider()
        self.sc, _ = review.deck.source()
        self.stage = stage

    def create(self, **kw):
        if self.stage == "induce" and kw.get("max_completion_tokens") != 8192:
            raise PermissionError("only induction and audit")
        return super().create(**kw)


def usage(root):
    files = list((root / "calls").glob("*.claim"))
    used = Counter()
    responses = 0
    for f in files:
        if f.with_suffix(".json").exists():
            data = read(f.with_suffix(".json"))
            responses += 1
            used.update({k: v for k, v in data["usage"].items() if type(v) is int})
    return dict(
        claims=len(files),
        responses=responses,
        usage=dict(used),
        provider=review.deck.GATEWAY,
        model=review.deck.MODEL,
    )


def main():
    import argparse
    import re
    from datetime import datetime

    from .. import pattern_candidates

    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["prepare", "induce"])
    a.add_argument("name")
    a.add_argument("--authorize")
    opt = a.parse_args()
    assert (
        __debug__
        and re.fullmatch("[a-z0-9_]+", opt.name)
        and os.environ["PYTHONHASHSEED"] == "0"
    )
    root = RUN / opt.name
    code = {
        Path(m.__file__).name: sha(Path(m.__file__))
        for m in (induction, review, policy, pattern_candidates, sys.modules[__name__])
    }
    if opt.command == "prepare":
        root.mkdir(parents=True)
        failures = reconstruct()
        dump(root / "cases.json", failures)
        dump(
            root / "plan.json",
            dict(
                previous=PIN,
                cases=sha(root / "cases.json"),
                code=code,
                cap=CAP,
                source=48,
                low=23,
                unique=len(failures),
                level_order=list(induction.LEVELS),
                api=0,
                updates=0,
            ),
        )
        print(sha(root / "plan.json"))
        return
    import msvcrt

    lock = (root / "induce.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    plan = read(root / "plan.json")
    assert (
        plan["code"] == code
        and sha(root / "cases.json") == plan["cases"]
        and plan["cap"] == CAP
    )
    assert not (root / "completed.json").exists()
    cases = read(root / "cases.json")
    assert cases == reconstruct()
    judge = Scoped(root, "induce", CAP, opt.authorize)
    dest = root / ("induce_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    dest.mkdir()
    dump(
        dest / "authorization.json",
        dict(scope="induce", limit=CAP, plan=sha(root / "plan.json")),
    )
    try:
        result = induction.induce(judge, dest, cases)
        status = dict(
            folder=dest.name,
            sha=sha(dest / "induction.json"),
            counts=result["counts"],
            **usage(root),
        )
        dump(root / "completed.json", status)
        print(status)
    finally:
        dump(dest / "usage.json", usage(root))


if __name__ == "__main__":
    main()
