"""Recheck all artifacts after training. No network calls."""

import ast
import math
import re

from ..opd_evolution_research import content_deck as deck
from . import ARMS, BASE, R, dump, load, read, rows, sha
from .checks import check_train
from .compare import ledger
from .grade import bind, budget
from .inputs import build_arm
from .tiecheck import report


def receipt():
    fit, dev = load()
    code = {}
    stats = {}
    for arm in ARMS:
        build_arm(arm)
        for pre in ["smoke_", ""]:
            p = R / (pre + arm + "01")
            check_train(p, arm, bool(pre))
            ck = read(p / "returned.json")
            assert ck["exit"] == 0 and sha(p / "return.tar") == ck["archive"]
            assert all(sha(p / k) == v for k, v in ck["files"].items())
            for fn in ["learn.py", "gpu.py"]:
                source = ast.dump(
                    ast.parse((p / "payload" / fn).read_text("utf-8-sig"))
                )
                assert code.setdefault(fn, source) == source
            assert read(p / "result/done.json")["teacher"] == BASE
            assert read(p / "verified.json")["empty"] == 0
            a = read(p / "audit.json")
            z = read(p / "result/done.json")
            out = rows(p / "result/responses.jsonl")
            stats[p.name] = dict(
                steps=z["steps"],
                ce=a["targets"],
                kl=a["online"],
                grad=[a["grad_min"], a["grad_max"]],
                delta=math.sqrt(sum(t["frobenius"] ** 2 for t in z["norms"].values())),
                seconds=z["seconds"],
                cue=sum(
                    bool(
                        re.search("以前|刚才|之前|曾经|上次|过的|还记得", x["content"])
                    )
                    for x in out
                ),
                cap=a["cap"],
            )
    for pref in ["smoke_", ""]:
        x, y = [rows(R / (pref + t + "01/result/rollouts.jsonl")) for t in ARMS[2:]]
        assert all(
            a["tokens"] == b["tokens"]
            and a["ce"] == b["ce"]
            and (a["kl_gradient"] == b["kl_gradient"]) == (i != 2)
            for i, (a, b) in enumerate(zip(x[:4], y[:4]))
        )
        assert all(a["weight"] == b["weight"] for a, b in zip(x, y))
    sc, refs = deck.source()
    for arm in ARMS:
        bind(arm, sc, refs)
    data = dict(
        stats=stats,
        fit=report(False),
        dev=report(True),
        teacher={
            k: ledger(R / k) for k in ["demo", "demo_retry", "review", "review_retry"]
        },
        paths=[str(p) for p in R.glob("*/verified.json")],
    )
    if not (R / "receipt.json").exists():
        dump(R / "receipt.json", data)
    assert read(R / "receipt.json") == data
    return data


if __name__ == "__main__":
    t = receipt()
    print(t["stats"])
    print(t["teacher"])
    print(budget())
