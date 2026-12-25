"""Replay the pinned Content grader from provider receipts, then aggregate within-student contrasts."""

import sys, json, csv, shutil
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from collections import Counter, defaultdict
from .panel import root, read, obj, dump, sha, line, it, raw
from ...opd_evolution_research.adaptive.review import deck
from ...opd_evolution_research.adaptive.policy import KEYS, quality

arms = "ABMPX"
names = dict(A="原卡选题", B="结构选题", M="加数学联系", P="本人追问", X="互换追问")
versus = {
    "B-A": "改选旧题",
    "M-B": "加入数学联系",
    "P-M": "加入本人追问",
    "P-X": "本人对互换",
    "X-M": "加入互换追问",
    "M-A": "选题与联系合用",
    "P-A": "三项合用",
}
cols = ["四维均分", "历史利用", "策略匹配", "连贯性", "理解与难度", "整体分"]


def vector(score):
    return [quality(score)] + [score[k] for k in KEYS] if score else [None] * 6


def aggregate(rows):
    d = np.array(
        [[float("nan") if v is None else v for v in values] for values in rows]
    )
    return np.nanmean(d, axis=0).tolist()


def sign(x):
    x = np.asarray(x)
    return [int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())]


def effect(rows, u, v):
    byq = defaultdict(list)
    diff = []
    bounds = [0, 0]
    unchanged = 0
    for x in rows:
        a, b = x["views"][u], x["views"][v]
        unchanged += a["content"] == b["content"]
        hi, lo = a["values"][0], b["values"][0]
        bounds[0] += (hi or 1) - (lo or 5)
        bounds[1] += (hi or 5) - (lo or 1)
        if hi is not None and lo is not None:
            byq[x["qid"]].append(hi - lo)
            diff.append(np.array(a["values"]) - b["values"])
    total = len(rows)
    assert diff
    group = np.asarray([[sum(v), len(v)] for v in byq.values()])
    draws = np.random.default_rng(42).integers(0, len(group), size=(20000, len(group)))
    sums = group[draws].sum(axis=1)
    ci = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975]).tolist()
    return dict(
        n=total,
        paired=len(diff),
        identical=unchanged,
        win_tie_loss=sign(np.array(diff)[:, 0]),
        q_win_tie_loss=sign(group[:, 0]),
        q=len(group),
        ci=ci,
        delta=np.mean(diff, axis=0).tolist(),
        bounds=[b / total for b in bounds],
        per_q={k: float(np.mean(v)) for k, v in byq.items()},
    )


def replay(out):
    plan = root / "plan02"
    gpu = root / "gpu02"
    content = root / "content"
    cfg = obj(content / "config.json")
    assert (
        cfg["plan"]
        == sha(plan / "plan.json")
        == obj(root / "authorization.json")["plan"]
    )
    assert (
        cfg["predictions"] == sha(gpu / "result/responses.jsonl")
        and obj(gpu / "verified.json")["n"] == 154
    )
    sc, _ = deck.source()
    results = {}
    calls = content / "calls"
    ledger = Counter()
    jobs = obj(content / "jobs.json")
    claims = {f.stem for f in calls.glob("*.claim")}
    assert len(claims) <= len(jobs) <= 154 and claims <= set(jobs)
    assert {k for k, v in jobs.items() if v["pred"]} == claims
    for k, j in jobs.items():
        assert k == (
            deck.bind(sc, j["pred"], j["gold"]) or "empty" + str(j["slots"][0][0])
        )
        score = None
        why = None
        if (calls / (k + ".json")).exists() or not j["pred"]:
            response = obj(calls / (k + ".json")) if j["pred"] else {}
            if response:
                assert response["model"] == cfg["model"]
                ledger.update(
                    {n: v for n, v in response["usage"].items() if type(v) == int}
                )

            def cached(**kwargs):
                assert deck.digest(kwargs["messages"]) == k
                return NS(
                    choices=[
                        NS(
                            message=NS(
                                content=response["choices"][0]["message"]["content"]
                            )
                        )
                    ]
                )

            client = NS(chat=NS(completions=NS(create=cached)))
            with patch.object(
                sys.modules["openai_helper"],
                "_get_openai_client",
                lambda *a, **kw: client,
            ):
                score, why, err = sc._grade_content_with_gpt(
                    sc.GradeConfig(cfg["model"], 0, 2500, 1, False),
                    j["pred"],
                    j["gold"],
                )
            saved = obj(calls / (k + ".score"))
            assert score == saved["scores"] and saved["slots"] == j["slots"]
        for i, arm in j["slots"]:
            assert (i, arm) not in results
            results[i, arm] = dict(key=k, values=vector(score), scores=score, reason=why)
    assert len(results) == 154
    replies = {(r["i"], r["arm"]): r for r in read(gpu / "result/responses.jsonl")}
    rows = []
    for x in read(plan / "cases.jsonl"):
        i = x["row"]
        ref = json.loads(raw[i - 1]["messages"][-1]["content"])
        r = {k: v for k, v in x.items() if k != "sample_id"}
        r.update(
            stem=it[x["qid"]]["stem"],
            old_stem=it[x["old"]]["stem"],
            new_stem=it[x["new"]]["stem"],
            reference=ref["content"],
            diagnosis_gold=ref["diagnosis"],
            views={},
        )
        for a in arms:
            z = i, ("B" if a == "A" and not x["changed"] else a)
            info = results[z]
            reply = replies[z]
            j = jobs[info["key"]]
            assert j["gold"] == sc._norm_text(ref["content"]) and j[
                "pred"
            ] == sc._norm_text(reply["content"])
            r["views"][a] = dict(
                **info,
                content=reply["content"],
                prompt_tokens=len(reply["prompt"]),
                reply_tokens=len(reply["tokens"]),
                reused=a != z[1],
            )
        line(out / "paired.jsonl", r)
        rows.append(r)
    assert len(rows) == 32
    with (out / "逐条回复.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "训练行",
                "当前题号",
                "当前题",
                "组别",
                "展示旧题号",
                "旧题",
                "预测诊断",
                "教学策略",
                "追问重点",
                "原始回复",
                *cols,
                "输入token",
                "输出token",
                "评分索引",
            ]
        )
        for r in rows:
            for a, v in r["views"].items():
                old = "old" if a == "A" else "new"
                focus = (
                    next(p["focus"] for p in rows if p["row"] == r["peer"])
                    if a == "X"
                    else r["focus"]
                    if a == "P"
                    else ""
                )
                w.writerow(
                    [
                        r["row"],
                        r["qid"],
                        r["stem"],
                        a + " " + names[a],
                        r[old],
                        r[old + "_stem"],
                        r["prediction"],
                        r["strategy"],
                        focus,
                        v["content"],
                        *v["values"],
                        v["prompt_tokens"],
                        v["reply_tokens"],
                        v["key"],
                    ]
                )
    summary = dict(
        arm={},
        effects={},
        calls=len(claims),
        usage=dict(ledger),
        unique=len(jobs),
        valid=sum(v["scores"] is not None for v in results.values()),
        replayed_api=0,
        config=cfg,
    )
    for a in arms:
        group = [r["views"][a] for r in rows]
        summary["arm"][a] = dict(
            n=len(group),
            valid=sum(bool(v["scores"]) for v in group),
            mean=aggregate([v["values"] for v in group]),
            mean_tokens=np.mean([v["reply_tokens"] for v in group]).item(),
        )
    for key in versus:
        summary["effects"][key] = effect(rows, key[0], key[2])
    summary["changed"] = effect([r for r in rows if r["changed"]], "B", "A")
    summary["exploratory_mode"] = {
        m: effect([r for r in rows if r["mode"] == m], "M", "B")
        for m in ("逐对撰写", "规则归并")
    }
    dump(out / "summary.json", summary)
    print("claims", summary["calls"], "valid", summary["valid"])
    for k, v in summary["arm"].items():
        print(k, v["mean"])
    for k, v in summary["effects"].items():
        print(k, v["win_tie_loss"], v["delta"], v["ci"])


if __name__ == "__main__":
    out = root / sys.argv[1]
    out.mkdir()
    shutil.copy2(__file__, out / "analysis.py")
    replay(out)
