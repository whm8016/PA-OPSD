"""Retry only unresolved IC requests after five-arm inference and first grading have finished."""

import msvcrt
import sys
from . import R, ORDER, hidden, rows, sha
from .score import D, CAP, count, invoke_ic, grade
from .stage import bind, prepare


def retry(attempt):
    hidden()
    assert 3 <= attempt <= 6
    with (R / "grading.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        old = prepare()
        remaining = []
        for arm in ORDER:
            dest = D / arm
            assert sha(dest / "responses.jsonl") == sha(
                R / "full02/result" / (arm + ".jsonl")
            )
            bundles = bind(arm, rows(dest / "responses.jsonl"), old)
            if arm in ("demo", "ce"):
                grade(arm, bundles)
            jobs = bundles["ic"]
            assert jobs == rows(dest / "ic.jsonl")
            eligible = [
                j for j in jobs if list(dest.glob("ic*/" + j["uid"] + ".claim"))
            ]
            pending = [
                j for j in eligible if not list(D.glob("*/ic*/" + j["uid"] + ".ok"))
            ]
            remaining.extend(pending)
            print(arm, count(), len(jobs), len(list(dest.glob("ic*/*.ok"))))
        if remaining:
            assert len(remaining) == len({j["uid"] for j in remaining})
            folder = D / "pending"
            folder.mkdir(exist_ok=True)
            invoke_ic(folder, remaining, attempt, CAP - count())
            print("total", count())


if __name__ == "__main__":
    retry(int(sys.argv[1]))
