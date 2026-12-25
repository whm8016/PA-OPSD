"""Verify group boundaries and deployed prompt lineage without calling a model."""

from datetime import datetime
from pathlib import Path
import sys
from . import R, read, rows, dump, sha, plan
from ..correction22 import card, qid, header
from ..dk_teacher128 import PANEL, MATCH


def audit(out):
    out.mkdir()
    cfg = read(R / "plan.json")
    assert cfg == plan()
    fixed = read(PANEL)
    train = MATCH / "sft420.jsonl"
    assert sha(train) == read(MATCH / "manifest.json")["hashes"][train.stem]
    pool = {v["id"] for v in rows(train)}
    assert (
        len(pool) == 420 and set(fixed["fit"]) <= pool and not set(fixed["dev"]) & pool
    )
    a = {}
    sequences = {}
    for arm, m in cfg["groups"].items():
        p = Path(m["old"]).parents[1] / "payload"
        dev = rows(p / "dev.jsonl")
        fit = rows(p / "fit.jsonl")
        assert (
            len(dev) == 140
            and len(fit) == 128
            and set(fixed["dev"]) == {x["id"] for x in dev}
            and set(fixed["fit"]) == {x["id"] for x in fit}
        )
        assert not {qid(x) for x in fit} & {qid(x) for x in dev}
        ys = rows(R / "full02/result" / (arm + ".jsonl"))
        seen = []
        n = 0
        for i, (x, y, z) in enumerate(zip(dev, ys, rows(m["old"]), strict=True), 1):
            assert (
                x["id"] == y["id"] == z["id"]
                and x["prediction"] == y["prediction"] == z["prediction"]
            )
            assert y["prompt"] == z["prompt"] and y["tokens"][:192] == z["tokens"]
            assert all(t not in y["tokens"][:-1] for t in (151643, 151645))
            now = header(x).split("时间: ")[1].splitlines()[0]
            for h in card(x)["可引用历史"]:
                n += 1
                if h.splitlines()[0] == "[" + qid(x) + "]":
                    seen.append(i)
                assert datetime.fromisoformat(
                    h.split("时间: ")[1].splitlines()[0]
                ) < datetime.fromisoformat(now)
        sequences[arm] = [y["prompt"] for y in ys]
        a[arm] = dict(
            fit=len(fit),
            dev=len(dev),
            dev_q=len({qid(x) for x in dev}),
            overlap=0,
            history=n,
            same_question_history=seen,
            future=0,
            matching_prefixes=len(ys),
            max_input=max(map(len, sequences[arm])),
            weights=m["weights"],
        )
    assert (
        sequences["M2u"] == sequences["M2"] == sequences["M1"]
        and sequences["ce"] == sequences["demo"]
    )
    assert [
        i
        for i, (u, v) in enumerate(zip(sequences["M2u"], sequences["ce"]), 1)
        if u != v
    ] == [46, 136]
    dump(out / "audit.json", dict(groups=a, fit_in_420=True, updates=0, api=0))


if __name__ == "__main__":
    audit(R / sys.argv[1])
