"""Paired development inference, with raw provider replay through the original parser."""

from collections import Counter
from unittest.mock import patch

import numpy as np

from ..dk_teacher128.compare import ledger, pair
from ..opd_evolution_research.adaptive.policy import KEYS
from . import ARMS, R, dump, header, lines, load, qid, read, rows, sha
from .grade import C, D, batches, deck, original, result

ALL = ("start", *ARMS)
NAMES = ("mean4", *KEYS)


def tagged():
    names = read(R / "formal_pair.json")["tags"]
    return {
        "start": rows(R / "baseline.jsonl"),
        **{k: rows(R / names[k] / "result/responses.jsonl") for k in ARMS},
    }


def replay(sc, job, raw):
    def intercept(**kw):
        assert deck.digest(kw["messages"]) == job["key"]
        assert (
            kw["temperature"] == 0
            and kw["model"] == deck.MODEL
            and kw["max_retries"] == 1
        )
        assert kw["max_completion_tokens"] == 2500
        assert raw["model"] == deck.MODEL
        return raw["choices"][0]["message"]["content"]

    with patch.object(sc, "chat_completion_with_retry", intercept):
        return sc._grade_content_with_gpt(
            sc.GradeConfig(deck.MODEL, 0, 2500, 1, False), job["pred"], job["gold"]
        )


def validate():
    sc, refs = deck.source()
    named = list(batches(sc, refs))
    assert len(named) == 1
    alljobs = {j["slot"]: j for k in ARMS for j in rows(D / (k + ".jsonl"))}
    assert len(alljobs) == 280
    schedule = read(D / "schedule.json")
    assert set(schedule["requests"]) == set(alljobs) - set(schedule["aliases"])
    expected = read(D / "config.json")
    assert expected == dict(
        commit=deck.UPSTREAM,
        sha=deck.GRADER,
        helper=deck.HELPER,
        gold=deck.REFERENCE,
        model=deck.MODEL,
        url=deck.GATEWAY,
        temperature=0,
        max_tokens=2500,
        authorized=300,
        extra_cap=20,
    )
    seq = []
    valid = 0
    for f in C.glob("*.claim"):
        j = read(f)
        slot = j["slot"]
        assert slot in schedule["requests"] and j["key"] == alljobs[slot]["key"]
        seq.append(j["seq"])
        if f.with_suffix(".json").exists():
            raw = read(f.with_suffix(".json"))
            si = f.with_suffix(".score")
            if not si.exists():
                raise ValueError("response missing score receipt: " + f.name)
            score = read(si)
            assert score["slot"] == slot and score["key"] == j["key"]
            parsed = replay(sc, alljobs[slot], raw)
            assert parsed[0] == score["scores"] and parsed[1] == score["reason"]
            valid += int(bool(parsed[0]))
    n, extra = original.budget(C)
    assert n <= 300 and extra <= 20 and sorted(seq) == list(range(1, n + 1))
    by_arm = {
        k: [result(j, alljobs, schedule["aliases"]) for j in rows(D / (k + ".jsonl"))]
        for k in ARMS
    }
    by_arm["start"] = [
        dict(origin="joint42", scores=v["scores"]) for v in rows(R / "baseline.jsonl")
    ]
    for k in ARMS:
        for j, s in zip(rows(D / (k + ".jsonl")), by_arm[k], strict=True):
            if not j["pred"]:
                assert not j["key"] and s["scores"] == replay(sc, j, None)[0]
            if s.get("scores"):
                assert set(s["scores"]) == set(KEYS) and all(
                    1 <= x <= 5 for x in s["scores"].values()
                )
    receipt = dict(
        config=expected,
        usage=ledger(C),
        retried=extra,
        replayed_valid=valid,
        cache_hits=len(schedule["aliases"]),
        origins={k: dict(Counter(v["origin"] for v in by_arm[k])) for k in ALL},
    )
    return by_arm, receipt


def matrix(items):
    scores = np.array(
        [
            [v["scores"][k] for k in KEYS] if v.get("scores") else [np.nan] * 5
            for v in items
        ],
        float,
    )
    return np.column_stack((scores[:, :4].mean(1), scores))


def summary(a):
    return {
        k: (float(np.nanmean(a[:, i])) if np.isfinite(a[:, i]).any() else None)
        for i, k in enumerate(NAMES)
    }


def contrasts(by_arm, dev):
    ids = np.array([qid(x) for x in dev])
    img = np.array(["image_" in header(x) for x in dev])
    assert len(set(ids)) == 92 and len(dev) == 140 and img.sum() == 54
    mat = {k: matrix(by_arm[k]) for k in ALL}
    stats = {}
    for k in ALL:
        ok = np.isfinite(mat[k][:, 0])
        stats[k] = dict(
            n=len(dev),
            success=int(ok.sum()),
            avg=summary(mat[k]),
            images=summary(mat[k][img]),
            text=summary(mat[k][~img]),
            bounds=[float(np.nan_to_num(mat[k][:, 0], nan=v).mean()) for v in (1, 5)],
        )
    assert abs(stats["start"]["avg"]["mean4"] - 3.1910714285714286) < 1e-10
    comparisons = {}
    for a, b in (("b", "a"), ("b", "start"), ("a", "start")):
        p = {
            key: pair(mat[a][:, i], mat[b][:, i], ids.tolist())
            for i, key in enumerate(NAMES)
        }
        for name, mask in [
            ("text", ~img),
            ("images", img),
            ("no_repeat", ~np.isin(np.arange(1, len(ids) + 1), [46, 136])),
        ]:
            p[name] = pair(mat[a][mask, 0], mat[b][mask, 0], ids[mask].tolist())
        delta = mat[a][:, 0] - mat[b][:, 0]
        if np.isfinite(delta).all():
            p["leave_one_question_out"] = [
                float(fn([delta[ids != k].mean() for k in set(ids)]))
                for fn in (min, max)
            ]
            p["equal_question_weight"] = float(
                np.mean([delta[ids == k].mean() for k in sorted(set(ids))])
            )
        comparisons[a + "-" + b] = p
    return dict(groups=stats, pairs=comparisons)


def main(folder):
    _, dev = load()
    judged, ledger_info = validate()
    report = contrasts(judged, dev)
    out = R / folder
    out.mkdir()
    pred = tagged()
    detail = []
    for i, x in enumerate(dev):
        item = dict(
            i=i + 1,
            q=qid(x),
            image="image_" in header(x),
            prediction=x["prediction"],
            id=x["id"],
        )
        for k in ALL:
            reply = pred[k][i]
            assert (
                x["id"] == reply["id"] and reply["prompt"] == pred["start"][i]["prompt"]
            )
            s = judged[k][i]
            item[k] = dict(
                content=reply["content"],
                tokens=len(reply["tokens"]),
                scores=s.get("scores"),
                origin=s["origin"],
                mean4=sum(s["scores"][v] for v in KEYS[:4]) / 4
                if s.get("scores")
                else None,
            )
        detail.append(item)
    assert len(detail) == 140
    lines(out / "responses.jsonl", detail)
    dump(
        out / "paired.json",
        dict(
            **report,
            accounting=ledger_info,
            files=dict(
                responses=sha(out / "responses.jsonl"),
                plan=sha(R / "plan.json"),
                evaluation=sha(R / "评测约定.md"),
                schedule=sha(D / "schedule.json"),
            ),
        ),
    )
    print("ledger", ledger_info)
    print("groups", [(k, j["success"], j["avg"]) for k, j in report["groups"].items()])
    print("paired", [(k, v["mean4"]) for k, v in report["pairs"].items()])


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
