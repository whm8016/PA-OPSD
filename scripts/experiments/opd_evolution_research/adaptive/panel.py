import difflib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..common import (
    BASE,
    PANEL,
    PARENT,
    ROOT,
    START,
    prompt,
    read,
    rows,
    sha,
)

HERE = Path(__file__).parent
RUN = BASE / "adaptive_tutor"
FROZEN = ROOT / "fit4201/payload"


def dump(f, v):
    with f.open("x", encoding="utf8") as w:
        json.dump(v, w, ensure_ascii=False, indent=2, allow_nan=False)


def line(f, v):
    with f.open("a", encoding="utf8") as w:
        print(json.dumps(v, ensure_ascii=False, allow_nan=False), file=w)


def norm(raw):
    s = unicodedata.normalize(
        "NFKC", raw.split("\n知识点:")[0].split("\nA:")[0].split(":", 1)[-1]
    )
    return re.sub(r"[^\w#]", "", re.sub(r"\d+", "#", s))


def inputs():
    root = BASE / "gold_split_20261120"
    g = root / "development/train.jsonl"
    path = BASE / "router_content_opd_20261212_r2/packet/train.jsonl"
    assert (
        sha(root / "split_manifest.json")
        == "d1497e692514c01ed09a26c69ac555272621f07d3877d0a2f86d11389be6bf5f"
    )
    manifest = read(root / "split_manifest.json")
    assert sha(g) == manifest["files"]["development/train.jsonl"]
    assert (
        sha(path) == "a9504fc6a9332d4e394f1bd0d319df4dd937deed48ada7f4f7b5388ba8b9bfea"
    )
    assert (
        sha(PANEL / "sft420.jsonl")
        == "8e4abd5ffa92d43ebf096c43294dc808ecb62a452824e94dce02a2557800dbca"
    )
    assert sha(PARENT / "adapter/adapter_model.safetensors") == START
    records = {x["sample_id"]: x for x in rows(g)}
    warm_inputs = {v["id"]: v["public"] for v in rows(PANEL / "sft420.jsonl")}
    warm = set(warm_inputs)
    assert (
        sha(PANEL / "neutral420.jsonl")
        == "134a8ff099ccb2a138efe360c5b8aeb69af371b9f225fa1160855c39846e24ed"
    )
    assert (
        sha(PARENT / "rollouts.jsonl")
        == "d9464115bfdaf69a6465572683a9e4b6ddc8cb021de3328491485868f388ae49"
    )
    prior_ids = set()
    for file in (
        PANEL / "sft420.jsonl",
        PANEL / "neutral420.jsonl",
        PARENT / "rollouts.jsonl",
    ):
        prior_ids.update(re.findall(r"\[(\d+)\]", file.read_text("utf8")))
    import numpy as np

    from ...study_cards.classifier_content import features, unpack

    pool = rows(path)
    assert (
        len(warm) == 420
        and len(pool) == len({x["id"].split("|")[0] for x in pool}) == 560
    )
    assert set(records) == set(manifest["ids"]["train"]) == {x["id"] for x in pool}
    assert {x["id"] for x in pool[:420]} == warm
    result = []
    refs = {}
    names = {}
    for i, x in enumerate(pool):
        k = x["id"]
        p = x["public"]
        raw = records[k]["messages"]
        assert records[k]["split"] == "train" and len(p) == 2
        past, now = raw[1]["content"].split("### CURRENT QUESTION\n")
        front, rest = p[1]["content"].split("学情记录\n")
        assert (
            front.startswith("当前题\n")
            and front[4:].strip() == now.split("\n\n### MEMORY QUERIES")[0].strip()
        )
        q = front.splitlines()[1][1:-1]
        time = datetime.fromisoformat(front.split("时间: ")[-1].splitlines()[0])
        card, tail = rest.split("\n预测诊断：")
        assert tail.splitlines()[0] == x["prediction"]
        if k in warm:
            assert p == warm_inputs[k]
        current, records_before = unpack(records[k])
        _, rebuilt, _ = features(current, records_before, (np.zeros(0), np.zeros(0)))
        assert rebuilt == json.loads(card), i
        history = rebuilt["可引用历史"]
        old = []
        success = []
        for h in history:
            assert (
                h in past
                and datetime.fromisoformat(h.split("时间: ")[-1].splitlines()[0]) < time
            )
            o = h.splitlines()[0][1:-1]
            old.append(o)
            success.append(h.endswith("结果: 正确"))
            names[o] = norm(h)
        names[q] = norm(front[4:])
        ref = records[k]["teacher_privileged"]["gold_reference"]
        assert (
            ref["content"] == json.loads(raw[2]["content"])["content"]
            and ref["content"].strip()
        )
        refs[i] = ref["content"]
        tags = [
            "history" if old else "none",
            "correct" if any(success) else "no_correct",
            "wrong" if not all(success) else "no_wrong",
            x["prediction"],
        ]
        if any(success) and not all(success):
            tags.append("mixed")
        result.append(
            dict(
                idx=i,
                id=k,
                q=q,
                public=p,
                old=old,
                tags=tags,
                warm=k in warm,
                image="question_" in front,
                ids=prompt(p),
            )
        )
    # Collapse near copies including aliases in the displayed histories.
    label = {q: q for q in names}

    def root_of(q):
        while label[q] != q:
            q = label[q]
        return q

    for i, q in enumerate(sorted(names)):
        a = names[q]
        for o in sorted(names)[:i]:
            b = names[o]
            if abs(len(a) - len(b)) > 0.23 * max(len(a), len(b)):
                continue
            if a != b and len(set(a) ^ set(b)) > 0.21 * max(len(a), len(b)):
                continue
            if a == b or (
                min(len(a), len(b)) >= 10
                and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.90
            ):
                label[root_of(q)] = root_of(o)
    referenced = {root_of(q) for q in prior_ids.intersection(names)}
    for x in result:
        x.update(
            cluster=root_of(x["q"]),
            prior=list(map(root_of, x["old"])),
            previous_reference=root_of(x["q"]) in referenced,
        )
    return result, refs


def split(data):
    seen = {q for x in data if x["warm"] for q in [x["cluster"], *x["prior"]]}
    seen.update(x["cluster"] for x in data if x["previous_reference"])
    grouped = defaultdict(list)
    for v in data:
        if not v["image"]:
            grouped[v["cluster"]].append(v)
    # Reserve previously unused learners for confirmation. Keep a whole stem in one role.
    sizes = {"confirm": 18, "source": 24, "gate": 24, "learn": 16}
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    people = [x for g in grouped.values() for x in g]
    # x[i,r] selects a learner. z[c,r] assigns a current question to a unique role.
    keys = [f"r{r}_{k}" for k in sizes for r in (1, 2)]
    labels = list(grouped)
    n = len(people)
    w = n + len(labels)
    m = w * len(keys)
    a = []
    b = []
    v = []
    lo = []
    hi = []

    def constrain(coefs, l, h):
        for j, c in coefs:
            a.append(len(lo))
            b.append(j)
            v.append(c)
        lo.append(l)
        hi.append(h)

    def z(c, r):
        return w * r + n + labels.index(c)

    upper = np.ones(m)
    for c in labels:
        constrain([(z(c, r), 1) for r in range(8)], 0, 1)
    for r, k in enumerate(keys):
        size = sizes[k.split("_")[1]]
        constrain([(w * r + i, 1) for i in range(n)], size, size)
        constrain([(z(c, r), 1) for c in labels], min(10, size), size)
        for c in labels:
            ids = [(w * r + i, 1) for i, x in enumerate(people) if x["cluster"] == c]
            constrain(ids + [(z(c, r), -4)], -4, 0)
            constrain(ids + [(z(c, r), -1)], 0, 4)
        for i, x in enumerate(people):
            if k.endswith("confirm") and (x["warm"] or x["cluster"] in seen):
                upper[w * r + i] = 0
            for c in set(x["prior"]).intersection(labels):
                constrain(
                    [(w * r + i, 1)] + [(z(c, t), 1) for t in range(8) if t != r], 0, 1
                )
    M = coo_matrix((v, (a, b)), shape=(len(lo), m))
    sol = milp(
        np.zeros(m),
        integrality=1,
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(M, lo, hi),
        options={"time_limit": 40},
    )
    assert sol.success, sol.message
    seed = "milp"
    result = {
        k: [x for i, x in enumerate(people) if sol.x[w * r + i] > 0.5]
        for r, k in enumerate(keys)
    }
    for k, a in result.items():
        for l, b in result.items():
            if k != l:
                assert not {x["cluster"] for x in a}.intersection(
                    z for x in b for z in [x["cluster"], *x["prior"]]
                )
    assert len({v["id"] for p in result.values() for v in p}) == 2 * sum(sizes.values())
    exposed = seen
    return result, dict(
        seed=seed,
        panels={
            k: dict(
                n=len(t),
                questions=len({v["q"] for v in t}),
                clusters=len({v["cluster"] for v in t}),
                warm=sum(v["warm"] for v in t),
                exposed=sum(v["cluster"] in exposed for v in t),
                tags=Counter(z for v in t for z in v["tags"]),
            )
            for k, t in result.items()
        },
    )
