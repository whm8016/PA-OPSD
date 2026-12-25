"""Preselect 24 students from the public development panel before loading any answers."""

import random
import shutil

from . import (
    BINDINGS,
    DEV,
    SAMPLE,
    SEED,
    SRC,
    TOTAL,
    N,
    dump,
    freeze,
    header,
    log,
    qid,
    read,
    rows,
    sha,
    signed,
    witness,
)


def document(x):
    body = header(x)
    assert body.startswith("当前题\n[" + qid(x) + "]\n")
    stem = body.split("\n", 2)[2].split("\n知识点:")[0].split("\n时间:")[0]
    assert stem.strip() and "\n结果:" not in stem and "\n时间:" not in stem
    return stem


def derive():
    for p, h in BINDINGS.items():
        assert sha(p) == h, p
    dev = rows(DEV)
    assert len(dev) == len({x["id"] for x in dev}) == 140
    assert len({qid(x) for x in dev}) == 92
    text_indices = [i for i, x in enumerate(dev) if "image_" not in header(x)]
    assert len(text_indices) == 86
    checked = witness.verify()
    assert len(checked) == 63 and set(checked) == {qid(dev[i]) for i in text_indices}
    chosen = random.Random(SEED).sample(text_indices, N)
    assert len(set(chosen)) == N
    by_q = {}
    for i in text_indices:
        q = qid(dev[i])
        stem = document(dev[i])
        assert by_q.setdefault(q, stem) == stem
    selected = [
        {"ix": i, "ordinal": i + 1, "id": dev[i]["id"], "q": qid(dev[i])}
        for i in chosen
    ]
    detail = {
        "population": 140,
        "text": 86,
        "text_questions": 63,
        "n": N,
        "distinct_questions": len({z["q"] for z in selected}),
        "batches": "3..6 source groups per reading",
        "seed": SEED,
        "groups": TOTAL,
        "total_occurrences": TOTAL * N,
        "sample_rule": "random.Random(20261220).sample(text_indices,24), enumeration order of DEV",
        "inputs": {p.as_posix(): h for p, h in BINDINGS.items()},
        "text_indices": text_indices,
        "selected": selected,
        "scores_read": 0,
        "predictions_read": 0,
        "api": 0,
        "training": 0,
    }
    return dev, checked, detail


def make(dest):
    _, _, meta = derive()
    for k in ("__init__.py", "panel.py"):
        shutil.copyfile(SRC / k, dest / k)
    dump(dest / "panel.json", meta)
    receipt = freeze(
        dest,
        "frozen.json",
        ["__init__.py", "panel.py", "panel.json"],
        seed=SEED,
        groups=TOTAL,
        count=N,
    )
    log(dest, "sample_locked", receipt=receipt)
    print(
        {
            "sample_sha": receipt,
            "people": N,
            "questions": meta["distinct_questions"],
            "occurrences": N * TOTAL,
        }
    )


def load():
    lock = signed(SAMPLE, "frozen.json")
    dev, checked, meta = derive()
    assert lock["seed"] == SEED and lock["count"] == N and lock["groups"] == TOTAL
    assert meta == read(SAMPLE / "panel.json")
    for name in ("__init__.py", "panel.py"):
        assert sha(SRC / name) == lock["files"][name]
    return dev, checked, meta["selected"]
