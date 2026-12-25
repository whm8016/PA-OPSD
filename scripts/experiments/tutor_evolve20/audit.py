"""Read raw vocabulary scores and recompute person-level, status-balanced effects."""

import math
from statistics import fmean
import numpy as np
from . import read, rows, dump, lines
from .lesson import ARMS, IDS3

PAIRS = (
    ("lesson", "generic"),
    ("lesson", "joint"),
    ("generic", "joint"),
    ("joint", "public"),
)
GROUPS = ("all", "both", "only_right", "only_wrong")


def metric(row, right, position):
    assert row["last_input"] == position and len(row["raw"]) == 3
    v = row["raw"]
    z = row["log_z"]
    top = row["top"]
    tv = row["top_raw"]
    assert len(set(top)) == len(top) == len(tv) == 5 and all(
        0 <= k < 152064 for k in top
    )
    assert all(math.isfinite(q) for q in [z, *v, *tv]) and max(v) <= tv[0] <= z + 1e-6
    assert sorted(tv, reverse=True) == tv
    assert sum(math.exp(q - z) for q in tv) <= 1.00002
    for branch, score in zip(IDS3, v, strict=True):
        assert score == tv[top.index(branch)] if branch in top else score <= tv[-1]
    p = [math.exp(q - z) for q in v]
    mass = sum(p)
    assert 0 < mass <= 1.00002
    ix = 0 if right else 1
    truth = p[ix]
    false = p[1 - ix]
    return dict(
        p_right=p[0],
        p_wrong=p[1],
        p_neutral=p[2],
        p_other=max(0.0, 1.0 - mass),
        p_true=truth,
        p_false=false,
        signed=truth - false,
        log_gap=v[ix] - v[1 - ix],
        three_true=truth / mass,
        three_false=false / mass,
        decisive=float(v[ix] > v[1 - ix]),
        three_win=float(v[ix] > max(v[1 - ix], v[2])),
    )


def average(items):
    return {k: fmean(x[k] for x in items) for k in items[0]}


def person(x, entries):
    result = {k: x[k] for k in ("id", "i", "qid", "cluster", "active")}
    result["n"] = len(entries)
    result["n_right"] = sum(v["right"] for v in entries)
    result["group"] = (
        "only_right"
        if result["n_right"] == len(entries)
        else "both"
        if result["n_right"]
        else "only_wrong"
    )
    for arm in ARMS:
        obj = {}
        for tag, subset in (
            ("all", entries),
            ("right", [v for v in entries if v["right"]]),
            ("wrong", [v for v in entries if not v["right"]]),
        ):
            if subset:
                obj[tag] = average([v[arm] for v in subset])
        if result["group"] == "both":
            obj["balanced"] = average([obj["right"], obj["wrong"]])
            obj["balanced"]["separation"] = (
                obj["right"]["p_right"] - obj["wrong"]["p_right"]
            )
        result[arm] = obj
    return result


def interval(samples, val):
    # Resample whole canonical question clusters, retaining person weights.
    keys = sorted(set(k["cluster"] for k in samples))
    values = np.asarray([float(val(k)) for k in samples], dtype=float)
    result = dict(
        delta=float(values.mean()),
        wins=int((values > 1e-10).sum()),
        losses=int((values < -1e-10).sum()),
        ties=int((np.abs(values) <= 1e-10).sum()),
        n=len(samples),
        clusters=len(keys),
        ci95=None,
    )
    if len(keys) > 1:
        ix = np.asarray([keys.index(k["cluster"]) for k in samples])
        groups = np.bincount(ix, weights=values)
        sizes = np.bincount(ix)
        chosen = np.random.default_rng(42).integers(
            0, len(keys), size=(5000, len(keys))
        )
        means = groups[chosen].sum(1) / sizes[chosen].sum(1)
        result["ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
    return result


def population(vertices):
    groups = {}
    for g in GROUPS:
        samples = [v for v in vertices if g == "all" or v["group"] == g]
        if not samples:
            continue
        item = dict(
            n=len(samples),
            qids=len(set(x["qid"] for x in samples)),
            clusters=len(set(x["cluster"] for x in samples)),
            items=sum(x["n"] for x in samples),
            arms={},
            delta={},
        )
        for arm in ARMS:
            target = {}
            for section in ("all", "right", "wrong", "balanced"):
                keep = [v[arm][section] for v in samples if section in v[arm]]
                if keep:
                    target[section] = dict(n=len(keep), **average(keep))
            item["arms"][arm] = target
        for a, b in PAIRS:
            pair = {}
            for section in ("all", "right", "wrong", "balanced"):
                keep = [v for v in samples if section in v[a]]
                if keep:
                    pair[section] = {
                        k: interval(keep, lambda s: s[a][section][k] - s[b][section][k])
                        for k in keep[0][a][section]
                    }
            item["delta"][a + "-" + b] = pair
        groups[g] = item
    return groups


def evaluate(cases, tasks, records):
    assert len(cases) == len(tasks) in (4, 128)
    assert len(records) == sum(len(t["items"]) for t in tasks)
    people = []
    detail = []
    it = iter(records)
    for x, t in zip(cases, tasks, strict=True):
        entries = []
        assert list(x["truth"]) == [v["old"] for v in t["items"]]
        for k in t["items"]:
            y = next(it)
            assert y["id"] == x["id"] == t["id"] and y["i"] == x["i"]
            assert (
                k["old"] == y["old"]
                and k["options"] == y["options"] == IDS3
                and k["prefix"] == y["prefix"]
            )
            assert list(y["values"]) == list(ARMS)
            right = x["truth"][k["old"]] == "正确"
            values = {
                a: metric(
                    y["values"][a], right, len(t["prompts"][a]) + len(k["prefix"]) - 1
                )
                for a in ARMS
            }
            if not x["active"]:
                assert values["lesson"] == values["generic"] == values["joint"]
            entries.append(
                dict(
                    id=x["id"],
                    i=x["i"],
                    qid=x["qid"],
                    cluster=x["cluster"],
                    old=k["old"],
                    right=right,
                    **values,
                )
            )
        detail.extend(entries)
        people.append(person(x, entries))
    groups = population(people)
    if len(people) == 128:
        assert [groups[g]["n"] for g in GROUPS] == [128, 93, 34, 1]
        assert len(detail) == 309 and sum(v["right"] for v in detail) == 183
    report = dict(
        groups=groups,
        n=len(people),
        n_items=len(detail),
        n_right=sum(x["right"] for x in detail),
        active=sum(x["active"] for x in cases),
        aggregation="status separately within person, balanced within mixed-status person; otherwise all card entries per person",
        primary=groups["both"]["delta"]["lesson-generic"]["balanced"]["signed"],
        bootstrap=dict(draws=5000, seed=42, unit="cluster"),
    )
    return report, people, detail


def pct(x):
    return f"{100 * x:.2f}"


def effect(e):
    interval = e["ci95"]
    q = f"{100 * e['delta']:+.2f}"
    if interval:
        q += f" [{100 * interval[0]:+.2f}, {100 * interval[1]:+.2f}]"
    return q + f"（升/同/降 {e['wins']}/{e['ties']}/{e['losses']}）"


def render(rep):
    if rep["n"] == 4:
        return f"# E 短批验收\n\n4 人、{rep['n_items']} 条旧题已核对四路分词、全词表概率、归约与固定权重。零更新，不报告短批效果。\n"
    g = rep["groups"]
    mixed = g["both"]
    full = g["all"]
    labels = {
        "public": "学生公开卡",
        "joint": "联合教师原文",
        "generic": "联合＋等长通用提醒",
        "lesson": "联合＋跨题核对动作",
    }
    articles = [
        "# 同一个题号之后，冻结教师会接“对、错、过”中的哪一个？",
        "",
        "固定训练池 128 人、57 题、53 个题干簇，未训练。原始 420 SFT 见过这批学生。统一给出一个真实旧题号，再让模型读卡辨认作答结果。题号由程序填入，这一步没有测模型自己会选择哪个题号。",
        "",
        f"309 条记录中 183 条答对，126 条答错。93 人的卡同时有对错，是主分析。另有 34 人只有对，1 人只有错。四组均用相同冻结权重。跨题条件通过的人数为 {rep['active']}/128。每条消息附加相同的前缀“小同学，[题号]这道题你之前答”。三种分支各占一个 token。下表给出全词表概率的百分数，‘过’是中性提及。",
        "",
        "|输入|全组对真实结果的概率|全组对相反结果的概率|全组‘过’|全组其余词|93 人中，对题说‘对’|93 人中，错题说‘对’|93 人两边等权的净概率|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        f = full["arms"][a]["all"]
        m = mixed["arms"][a]
        articles.append(
            "|"
            + "|".join(
                [
                    labels[a],
                    *[pct(f[k]) for k in ("p_true", "p_false", "p_neutral", "p_other")],
                    pct(m["right"]["p_right"]),
                    pct(m["wrong"]["p_right"]),
                    pct(m["balanced"]["signed"]),
                ]
            )
            + "|"
        )
    articles += [
        "",
        "净概率取真实结果的概率减相反结果的概率。主分析先分开算每人的对题和错题，再给两类各一半权重，最后按人等权平均。全组每人先平均卡内所有题。下列差值均为百分点，95% 区间按题干簇自助抽样 5000 次。",
        "",
    ]
    for a, b in PAIRS:
        pair = a + "-" + b
        stats = mixed["delta"][pair]
        articles.append(
            f"- {labels[a]}减{labels[b]}。93 人净概率 {effect(stats['balanced']['signed'])}，128 人净概率 {effect(full['delta'][pair]['all']['signed'])}。"
        )
    articles += [
        "",
        "主对照用同长度通用提醒控住额外提示的长度和查题活动。"
        + f"93 人中，正确旧题说‘对’的变化为 {effect(mixed['delta']['lesson-generic']['right']['p_right'])}，错误旧题说‘对’的变化为 {effect(mixed['delta']['lesson-generic']['wrong']['p_right'])}。",
        "",
        "同一人工抽象的核对动作在每份留题证据中重新验收。若每次都通过，则只能辨认这条提示的作用，不能单独归因给从旧稿筛选经验的算法。联合教师已带成功题号清单，公开卡与联合教师存在多处差异。此结果不能说明部署学生的自由回答或教学质量改善，也没有验证多代自进化。",
        "",
        "逐人和逐条明细见 [people.jsonl](people.jsonl)、[items.jsonl](items.jsonl)，原始分值见 [forward.jsonl](result/forward.jsonl)。",
    ]
    return "\n".join(articles) + "\n"


def write(job, rep, people, detail):
    for k, payload in (
        ("audit.json", rep),
        ("people.jsonl", people),
        ("items.jsonl", detail),
    ):
        path = job / k
        save, load = (dump, read) if k.endswith(".json") else (lines, rows)
        if not path.exists():
            save(path, payload)
        assert load(path) == payload
    path = job / "结果.md"
    body = render(rep)
    if not path.exists():
        with path.open("x", encoding="utf8") as f:
            f.write(body)
    assert path.read_text("utf8") == body
