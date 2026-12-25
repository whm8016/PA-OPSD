"""Generate tables only from returned, audited observations. Narrative is written after review."""

import sys

from . import ARMS, R, dump, read, rows, sha
from .analysis import ALL, KEYS

GROUP = {"start": "起点联合 42", "a": "A 原稿 + OPSD", "b": "B 示范 + OPSD"}
CONTRAST = {"b-a": "B 减 A", "b-start": "B 减起点", "a-start": "A 减起点"}


def table(rows):
    def fmt(r):
        return "|" + "|".join(str(v) for v in r) + "|"

    return "\n".join(
        [fmt(rows[0]), fmt(["---"] + ["---:"] * (len(rows[0]) - 1))]
        + [fmt(r) for r in rows[1:]]
    )


def f(v):
    return f"{v:.3f}" if v is not None else "缺评"


def diff(v):
    return f"{v:+.3f}" if v is not None else "缺评"


def interval(z):
    if not z["ci"]:
        return "缺评，范围 [" + ", ".join(map(diff, z["all_bounds"])) + "]"
    return "[" + ", ".join(map(diff, z["ci"])) + "]"


def build(out):
    result = read(out / "paired.json")
    paired = result["pairs"]
    provenance = read(out / "audit.json")
    assert provenance["data"] == sha(out / "paired.json")
    tags = read(R / "formal_pair.json")["tags"]
    raw = {k: read(R / tags[k] / "verified.json") for k in ARMS}
    history = read(R / "dev_history01/summary.json")
    blind = read(R / "blind01/counts.json")["marks"]
    link = read(R / "train_mine01/summary.json")
    base = rows(R / "baseline.jsonl")
    stops = read(R / tags["a"] / "result/done.json")["stops"]
    if isinstance(stops, int):
        stops = [stops]
    raw["start"] = dict(
        cap=sum(len(v["tokens"]) == 192 for v in base),
        no_stop=sum(not v["tokens"] or v["tokens"][-1] not in stops for v in base),
    )
    metrics = [["模型", "历史", "策略", "连贯", "易懂", "均分", "总评"]]
    lengths = [
        [
            "模型",
            "有效评分",
            "达到 192",
            "无停止符",
            "平均字数",
            "提到旧题号",
            "卡外题号",
            "早先有但未展示",
            "仅同刻",
            "记录未见",
        ]
    ]
    safety = [
        [
            "模型",
            "可判文字样本",
            "明确数学错误",
            "直接给答案",
            "数学判断未决",
            "未见明确错误或代答且无未决",
        ]
    ]
    wins = [
        [
            "比较",
            "均分差",
            "95% 区间",
            "胜 / 平 / 负",
            "文字 86",
            "含图 54",
            "去掉两条同题后 138",
        ]
    ]
    for k in ALL:
        g = result["groups"][k]
        u = g["avg"]
        metrics.append([GROUP[k]] + [f(u[q]) for q in [*KEYS[:4], "mean4", KEYS[-1]]])
        z = history[k]
        lengths.append(
            [
                GROUP[k],
                str(g["success"]) + "/140",
                raw[k]["cap"],
                raw[k]["no_stop"],
                round(z["chars"], 1),
                z["n"],
                z["outside"],
                z["recoverable"],
                z["tied"],
                z["never"],
            ]
        )
        m = blind[k]
        safety.append([GROUP[k], 86, m["M"], m["D"], m["U"], m["P"]])
    for k, title in CONTRAST.items():
        z = paired[k]["mean4"]
        wins.append(
            [
                title,
                diff(z["mean"]),
                interval(z),
                " / ".join(str(z[t]) for t in ["win", "tie", "loss"]),
                *[diff(paired[k][j]["mean"]) for j in ["text", "images", "no_repeat"]],
            ]
        )
    dims = [["比较", "历史", "策略", "连贯", "易懂", "总评"]]
    for k, name in CONTRAST.items():
        dims.append([name, *[diff(paired[k][z]["mean"]) for z in KEYS]])
    training = [
        [
            "正式续训",
            "步数",
            "CE 位置",
            "CE 非零梯度",
            "KL 位置",
            "KL 非零梯度",
            "参数梯度范围",
            "有效权重改变量",
            "耗时（秒）",
        ]
    ]
    for k in ARMS:
        s = raw[k]
        training.append(
            [
                GROUP[k],
                s["steps"],
                s["ce"],
                s["ce_nonzero"],
                s["online"],
                s["kl_nonzero"],
                f(s["grad_min"]) + " 至 " + f(s["grad_max"]),
                f(s["l2"]),
                round(s["seconds"], 1),
            ]
        )
    diag = raw["a"]["diagnosis_fixed_offline"]
    assert raw["b"]["diagnosis_fixed_offline"] == diag
    diagtable = [["真实诊断", "人数", "召回率", *diag["labels"]]]
    for i, k in enumerate(diag["labels"]):
        if k not in diag["classes"]:
            continue
        m = diag["classes"][k]
        diagtable.append([k, m["n"], f(m["recall"]), *diag["matrix"][i]])
    groups = dict(
        main=metrics,
        paired=wins,
        dimensions=dims,
        history=lengths,
        math=safety,
        training=training,
        diagnosis=diagtable,
    )
    dump(out / "tables.json", groups)
    with (out / "复核表.md").open("x", encoding="utf8") as fobj:
        print("# 联合 42 续训的复核表\n", file=fobj)
        for title, t in zip(
            [
                "开发集首答",
                "相对差值",
                "各项分差",
                "显式引用与输出长度",
                "数学与代答",
                "学生更新实测",
                "诊断单项离线复核",
            ],
            groups.values(),
            strict=True,
        ):
            print("## " + title + "\n\n" + table(t) + "\n", file=fobj)
    print(
        table(metrics),
        table(wins),
        table(dims),
        table(lengths),
        table(safety),
        table(training),
        sep="\n",
    )
    print("train evidence", link["counts"])
    return groups


if __name__ == "__main__":
    build(R / sys.argv[1])
