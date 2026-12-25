"""Numerical reproduction and counterfactual diagnostics. No new fit."""

from pathlib import Path

import numpy as np

from ..event_readout.score import compare, metrics
from ..event_readout.stress import personal
from .common import LABELS, go, lines, load, read, sha, write


def run(out, folder):
    p = Path(folder)
    iso = p / "isolate01"
    d = p / "data01"
    assert sha(iso / "predictions.jsonl") == load(iso / "receipt.json")["digest"]
    r0 = list(read(p / "replay03/all.jsonl"))
    history = list(read(d / "public.jsonl"))
    rows = list(read(p / "eval02/paired.jsonl"))
    codes = {k: x for k, x in zip(LABELS, "RCPT", strict=True)}
    for i, (r, v, r1, b, h) in enumerate(
        zip(
            rows,
            read(iso / "predictions.jsonl"),
            read(p / "eval01/paired.jsonl"),
            r0[420:],
            history[420:],
            strict=True,
        )
    ):
        assert r["id"] == v["id"] == r1["id"] == b["id"] == h["id"]
        assert all(r["diagnosis"][k] == val for k, val in r1["diagnosis"].items())
        pred = r["diagnosis"]
        pred.update({k: LABELS[j] for k, j in v["diagnosis"].items()})
        assert all(
            pred[q + "_calibrated"] == pred[q + "_replay"] for q in ["prefix", "strict"]
        )
        r["body"] = h["hist"][-1]["body"]
        r["ordinal"] = i % 140 + 1
        r["static_status"] = b["manual"]
        r["seed_prediction"] = "".join(
            "RCPT"[z] for z in b["seed"]["strict_joint_strict"]
        )
        r["previous_T_rank"] = int(
            1
            + np.flatnonzero(
                np.argsort(-np.array(b["prob"]["strict_joint_strict"])) == 3
            )[0]
        )
        r["previous_T_prob"] = b["prob"]["strict_joint_strict"][3]
        r["add_ties_fixed_weights"] = b["diagnosis"]["strict_joint_prefix"]
        r["old_without_memory_loss"] = b["diagnosis"]["strict_contrast_strict"]
    report = {}
    for split in ("stage2", "dev"):
        s = [r for r in rows if r["split"] == split]
        data = {k: metrics(s, k) for k in s[0]["diagnosis"]}
        stats = {}
        for k in (
            "prefix_calibrated",
            "strict_calibrated",
            "prefix_isolate",
            "released",
        ):
            stats[k] = personal(s, k)
        rivals = {
            k: compare(s, k, "released")
            for k in ("prefix_isolate", "prefix_calibrated")
        }
        subset = {}
        for label, part in [
            ("pure", [r for r in s if not r["seen"]]),
            ("no_ties", [r for r in s if r["n"] == 199]),
        ]:
            subset[label] = {
                k: metrics(part, k)
                for k in (
                    "released",
                    "prefix_calibrated",
                    "prefix_isolate",
                    "strict_calibrated",
                )
            }
        report[split] = {
            "metrics": data,
            "personal": stats,
            "compare": rivals,
            "subsets": subset,
        }
        print(
            split,
            [
                (k, v["correct"], round(v["macro"], 4), v["cm"][3][3])
                for k, v in data.items()
                if k.startswith("prefix_")
                and k[7:].startswith(("replay", "isolate", "shuffle"))
            ],
        )
        print(stats)
    lines(out / "paired.jsonl", rows)
    write(out / "summary.json", report)
    lines_md = [
        "# 迁移不足逐人重放",
        "",
        "行号按每组 140 人的原顺序从 1 开始。R 遗忘，C 概念，P 程序性错误，T 迁移不足。这里所有人的参考均为 T。旧严格模型按 42、137、2026 顺序列单种子预测，最后按平均概率取最高类别。旧加同刻只换事件和统计，权重不变。新严格和原前缀是两套分别训练、折外校准的模型。去旧题重合保持原前缀和阈值，训练题对另排除外部当前题出现在旧题一侧的情况。",
        "",
    ]
    for split in ["dev", "stage2"]:
        lines_md.extend(
            [
                "## " + split,
                "",
                "|行|题号|相关同刻条数|旧严格三次|旧严格最终|T 概率|T 排名|旧加同刻|旧去 Memory 损失|新严格|新原前缀|去旧题重合|Harness|",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in rows:
            if r["split"] != split or r["gold"] != LABELS[3]:
                continue
            a = r["diagnosis"]
            vals = [
                r["ordinal"],
                r["qid"],
                r["ties"],
                r["seed_prediction"],
                codes[a["strict_joint"]],
                round(r["previous_T_prob"], 3),
                r["previous_T_rank"],
                codes[r["add_ties_fixed_weights"]],
                codes[r["old_without_memory_loss"]],
                *[
                    codes[a[k]]
                    for k in (
                        "strict_calibrated",
                        "prefix_calibrated",
                        "prefix_isolate",
                        "released",
                    )
                ],
            ]
            lines_md.append("|" + "|".join(map(str, vals)) + "|")
        lines_md.append("")
    (out / "逐人复盘.md").write_text("\n".join(lines_md), encoding="utf8")


if __name__ == "__main__":
    go(run)
