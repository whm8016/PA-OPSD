"""Public-only feature and baseline extraction. No reference access."""

import functools
import json
import math
import operator
import re
from collections import Counter
from itertools import pairwise

import numpy as np

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.opd_evolver.method_retrieval import mem, ranked
from scripts.experiments.training_free_memory.evidence_executor import execute

from .. import router_packet as packet

data = packet.data
src = packet.tb.offline.SOURCE


def shared(a, b):
    return len(a & b) / max(1, len(a | b))


def atoms(t):
    body = mem.stem(t)
    ops = set(
        re.findall(
            r"扩大|缩小|余数|平均|相同|同时|增加|减少|差|和|倍|比|至少|至多|最大|最小|面积|周长|相遇|追及|速度|时间|正好|恰好|剩|共|几种|多少种|[+\-×÷=]",
            body,
        )
    )
    return set(pairwise(body)), ops


def features(row, engine):
    public = {"sample_id": row["sample_id"], "messages": row["messages"][:2]}
    cur, hist = packet.tb.cc.unpack(public)
    raw = {"history_info": hist, "question_info": cur}
    base = ranked(raw, 3)
    c = fields(cur)
    H = list(map(fields, hist))
    if any(h["date"] > c["date"] for h in H):
        raise ValueError("future")
    tags = set(c["concepts"])
    g, ops = atoms(cur)
    N = len(hist)
    freq = Counter(h["qid"] for h in H)
    pool = []
    for i, (s, h) in enumerate(zip(hist, H, strict=True), 1):
        days = (c["date"] - h["date"]).total_seconds() / 86400
        if days <= 0 or h["qid"] == c["qid"] or h["result"] not in ("正确", "错误"):
            continue
        b = set(h["concepts"])
        u, v = atoms(s)
        sim = shared(tags, b)
        lex = shared(g, u)
        right = int(h["result"] == "正确")
        dt = math.log1p(days)
        pool.append(
            {
                "pos": i,
                "q": h["qid"],
                "unique": freq[h["qid"]] == 1,
                "x": [
                    sim,
                    lex,
                    shared(ops, v),
                    int(bool(tags & b)),
                    right,
                    dt,
                    math.log(1 + N - i),
                    int(
                        bool(
                            c["concepts"]
                            and h["concepts"]
                            and c["concepts"][-1] == h["concepts"][-1]
                        )
                    ),
                    len(tags & b) / max(1, len(tags)),
                    len(g & u) / max(1, len(g)),
                    sim * right,
                    lex * right,
                    sim * lex,
                    sim / (1 + days),
                    lex / (1 + days),
                    int(s.splitlines()[1][:2] == cur.splitlines()[1][:2]),
                    int(i == N),
                    int(sim == 1),
                ],
            }
        )
    queries = re.findall(
        r"^- Q\d+: (.+)$",
        public["messages"][1]["content"].split("### MEMORY QUERIES\n")[-1],
        re.MULTILINE,
    )
    if len(queries) != 3:
        raise ValueError(row["sample_id"])
    events = list(enumerate(H, 1)) + [(0, c)]
    old = [execute(q, k, events) for k, q in enumerate(queries[:2])]
    out = engine.predict(public)
    card = json.loads(
        out["public"][1]["content"].split("学情记录\n")[1].split("\n预测诊断")[0]
    )
    cardpos = [hist.index(s) + 1 for s in card["可引用历史"]]
    v = packet.router.qp.vector(public)[0]
    info = [None if x is None or np.isnan(x) else float(x) for x in v[1:11]]
    return {
        "id": out["id"],
        "qid": c["qid"],
        "prefix": out["prediction"],
        "hist": info,
        "ties": sum(h["date"] == c["date"] for h in H),
        "old": old,
        "queries": queries,
        "pool": pool,
        "card": cardpos,
        "base": {k: [r["position"] for r in a] for k, a in base.items()},
    }


def prepare(out):
    from threadpoolctl import threadpool_limits

    from ..public_router import PublicRouter

    engine = PublicRouter()
    data.verify(src)
    parts = [
        data.read_jsonl(src / f)
        for f in ("sft_memory_first.jsonl", "stage2.jsonl", data.DEV_PROMPTS)
    ]
    assert list(map(len, parts)) == [420, 140, 140]
    for i, p in enumerate(parts):
        for q in parts[:i]:
            assert not any(data.overlaps(p, q).values())
    rows = functools.reduce(operator.iadd, parts, [])
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "ids": [r["sample_id"] for r in rows],
                "source": data.digest(src / "manifest.json"),
                "code": data.digest(__file_path()),
                "limits": [420, 140, 140],
            }
        )
    )
    with (
        threadpool_limits(1),
        (out / "public.jsonl").open("x", encoding="utf8") as stream,
    ):
        for i, r in enumerate(rows):
            rec = features(r, engine)
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(i, flush=True)


def __file_path():
    from pathlib import Path

    return Path(__file__)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    try:
        prepare(out)
    except Exception:
        (out / "status").write_text("failed")
        raise
    (out / "status").write_text("complete")
