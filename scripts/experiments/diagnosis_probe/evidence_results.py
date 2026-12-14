"""Summarize the two evidence arms after both pinned LongTutor score files exist."""

import re
from collections import Counter
from statistics import mean

from scripts.experiments.action_distillation.analyze import DIMENSIONS, pair
from scripts.experiments.diagnosis_probe import baseline, baseline_summary, offline
from scripts.experiments.gold_evidence_first import data
from scripts.experiments.longtutor_reeval import run as official

ROOT = data.ROOT / "outputs/pa_opsd/strong_baseline_20261129"
GPU = ROOT / "autodl_49862"
GROUPS = ("base", "sft", "current", "history")


def audit_citations(ids, inputs, candidates):
    """Check literal cited IDs and dated outcomes; keep free-form claims for separate reading."""
    rows = []
    summaries = {arm: Counter() for arm in candidates}
    for key in ids:
        sample = inputs[key]
        current = offline.fields(sample["question_info"])
        prior = [offline.fields(text) for text in sample["history_info"][-200:]]
        visible = {r["qid"] for r in prior}
        dated = {
            (r["qid"], r["date"].isoformat(), r["result"])
            for r in prior
            if r["date"] and current["date"] and r["date"] < current["date"]
        }
        row = {"sample_id": key}
        for arm, preds in candidates.items():
            reason = preds[key]["reason"]
            cited = re.findall(r"\[(\d+)\]", reason)
            absent = [v for v in cited if v not in visible and v != current["qid"]]
            facts = re.findall(
                r"\[(\d+)\][（(](\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)[)）](正确|错误)",
                reason,
            )
            bad = [f for f in facts if f not in dated]
            row[arm] = {
                "reason": reason,
                "cited_ids": cited,
                "absent_ids": absent,
                "dated_outcomes": facts,
                "unmatched": bad,
            }
            summaries[arm].update(
                {
                    "rows": 1,
                    "with_any_id": int(bool(cited)),
                    "with_absent_id": int(bool(absent)),
                    "with_dated_outcome": int(bool(facts)),
                    "with_unmatched_dated_outcome": int(bool(bad)),
                }
            )
        rows.append(row)
    data.write_rows(GPU / "reason_audit_by_id.jsonl", rows)
    return summaries


def blind_summary(ids, qids):
    folder = GPU / "generation/blind"
    key = {r["token"]: r for r in data.read_json(folder / "key.json")}
    rows = data.read_jsonl(folder / "ratings.jsonl")
    if (
        {r["token"] for r in rows} != set(key)
        or len(rows) != len(key)
        or len(key) != 300
    ):
        raise ValueError("Blind ratings are incomplete")
    full, reverse = {}, {}
    for row in rows:
        pointer = key[row["token"]]
        dest = reverse if row["token"].endswith("_reverse") else full
        for side, arm in zip(("A", "B"), pointer["arms"], strict=True):
            r = row["rating"][side] if row["status"] == "ok" else {}
            verified = bool(row.get("quote_verified", {}).get(side))
            content_ok = bool(
                r
                and r["math"] == "yes"
                and r["executable"] == "yes"
                and r["leak"] == "no"
                and r["history"] != "unsupported"
            )
            dest[pointer["sample_id"], arm] = {
                **r,
                "quote_verified": verified,
                "status": row["status"],
                "safe": bool(content_ok and verified and r["action"] == "yes"),
                "content_usable": content_ok,
            }
    by_id = [
        {"sample_id": k, "qid": qids[k], **{arm: full[k, arm] for arm in GROUPS}}
        for k in ids
    ]
    data.write_rows(GPU / "blind_by_id.jsonl", by_id)
    result = {}
    for arm in GROUPS:
        v = [r[arm] for r in by_id]
        result[arm] = {
            "safe": sum(x["safe"] for x in v),
            "content_usable": sum(x["content_usable"] for x in v),
            "action_with_quote": sum(
                x.get("action") == "yes" and x["quote_verified"] for x in v
            ),
            "math_wrong": sum(x.get("math") == "no" for x in v),
            "math_unknown": sum(x.get("math") == "unknown" for x in v),
            "reveals_answer": sum(x.get("leak") == "yes" for x in v),
            "history_unsupported": sum(x.get("history") == "unsupported" for x in v),
            "unverified_quote": sum(not x["quote_verified"] for x in v),
            "status": dict(Counter(x["status"] for x in v)),
        }
    for a, b in [("base", "sft"), ("current", "history"), ("sft", "history")]:
        result[f"{b}_vs_{a}"] = pair(
            [int(r[a]["safe"]) for r in by_id],
            [int(r[b]["safe"]) for r in by_id],
            [qids[k] for k in ids],
        )

    def comparable(row):
        return (
            row["status"] == "ok"
            and row["quote_verified"]
            and row.get("math") != "unknown"
        )

    both = [
        (full[k], v)
        for k, v in reverse.items()
        if comparable(full[k]) and comparable(v)
    ]
    result["reverse_agreement"] = {
        "matched": sum(a["safe"] == b["safe"] for a, b in both),
        "comparable": len(both),
        "total": len(reverse),
    }
    calibration = ROOT / "local/blind_calibration_20.jsonl"
    if calibration.exists():
        comparisons = []
        for r in data.read_jsonl(calibration):
            pointer = key[f"archived_{r['case']:03d}"]
            graded = full[pointer["sample_id"], pointer["arms"]["AB".index(r["slot"])]]
            review = (
                r["action"]
                and r["math"] == "yes"
                and r["executable"]
                and not r["reveals_answer"]
                and not r["unsupported_past"]
            )
            if comparable(graded) and r["math"] != "unknown":
                comparisons.append((review, graded["safe"]))
        result["calibration_agreement"] = {
            "matched": sum(a == b for a, b in comparisons),
            "comparable": len(comparisons),
            "total": len(data.read_jsonl(calibration)),
            "cross_counts": dict(Counter(f"{int(a)}_{int(b)}" for a, b in comparisons)),
        }
    return result


def summarize():
    old = baseline.OLD_OFFICIAL
    ids = data.read_json(old / "bundle/manifest.json")["ids"]
    local = {
        r["sample_id"]: r for r in data.read_jsonl(ROOT / "local/official_paired.jsonl")
    }
    qids = {k: local[k]["qid"] for k in ids}
    paths = {
        "base": old / "base.metrics.jsonl",
        "sft": old / "sft.metrics.jsonl",
        **{
            a: GPU / "official_dk" / a / f"{a}.metrics.jsonl"
            for a in ("current", "history")
        },
    }
    scored = {a: official.prediction_rows(p, ids) for a, p in paths.items()}
    truth = [scored["base"][k]["diagnosis_gold"] for k in ids]

    def label(v):
        return v if v in offline.run.LABELS else None

    predictions = {
        arm: [label(rows[k]["diagnosis_pred"]) for k in ids]
        for arm, rows in scored.items()
    }
    features = {
        r["sample_id"]: r["facts"]
        for r in data.read_jsonl(ROOT / "local/reason_fact_dev.jsonl")
    }
    strata = {}
    for name, subset in [
        ("no_matching_record", [i for i, k in enumerate(ids) if features[k][0] == 0]),
        ("matching_record", [i for i, k in enumerate(ids) if features[k][0] > 0]),
    ]:
        strata[name] = {
            a: offline.summary(
                [truth[i] for i in subset], [predictions[a][i] for i in subset]
            )
            for a in GROUPS
        }
    raw = {
        "base": old / "bundle/base.jsonl",
        "sft": old / "sft.jsonl",
        **{a: GPU / "generation" / f"{a}_140.jsonl" for a in ("current", "history")},
    }
    citations = audit_citations(
        ids,
        official.prediction_rows(old / "bundle/inputs.jsonl", ids),
        {a: official.prediction_rows(p, ids) for a, p in raw.items()},
    )
    metrics, fields = {}, {}
    for arm, rows in scored.items():
        if any(
            rows[k]["diagnosis_gold"] != t
            and not (
                rows[k]["diagnosis_gold"] == ""
                and rows[k]["content_reason"].startswith("worker_error:")
            )
            for k, t in zip(ids, truth, strict=True)
        ):
            raise ValueError(f"{arm} diagnosis references differ")
        cols = [rows[k]["content_scores"] for k in ids]
        fields[arm] = {d: [c[d] if c else None for c in cols] for d in DIMENSIONS}
        fields[arm]["four"] = [
            mean(c[d] for d in DIMENSIONS) if c else None for c in cols
        ]
        fields[arm]["official_diagnosis_accuracy"] = [
            int(rows[k]["diagnosis_correct"]) for k in ids
        ]
        fields[arm].update(
            {
                f"Q{i + 1}": [int(rows[k]["memory_correct"][i]) for k in ids]
                for i in range(3)
            }
        )
        metrics[arm] = {
            "diagnosis": offline.summary(truth, predictions[arm]),
            "content_scored": sum(c is not None for c in cols),
            **{
                name: (
                    mean(valid)
                    if (valid := [v for v in values if v is not None])
                    else None
                )
                for name, values in fields[arm].items()
            },
        }
    clusters = [qids[k] for k in ids]
    contrasts = {}
    for a, b in [
        ("base", "sft"),
        ("current", "history"),
        ("sft", "history"),
        ("sft", "current"),
    ]:
        contrasts[f"{b}_vs_{a}"] = {
            **baseline_summary.paired_delta(
                clusters, truth, predictions[a], predictions[b]
            ),
        }
        for d, left in fields[a].items():
            right = fields[b][d]
            keep = [
                i
                for i in range(len(ids))
                if left[i] is not None and right[i] is not None
            ]
            contrast = (
                pair(
                    [left[i] for i in keep],
                    [right[i] for i in keep],
                    [clusters[i] for i in keep],
                )
                if keep
                else {}
            )
            contrasts[f"{b}_vs_{a}"][d] = {**contrast, "paired_n": len(keep)}
    blind = blind_summary(ids, qids)
    data.write_rows(
        GPU / "official_all_by_id.jsonl",
        (
            {
                "sample_id": k,
                "qid": qids[k],
                "gold": truth[i],
                **{
                    a: {
                        "diagnosis": predictions[a][i],
                        **{n: v[i] for n, v in fields[a].items()},
                    }
                    for a in GROUPS
                },
            }
            for i, k in enumerate(ids)
        ),
    )
    billing = {
        a: data.read_json(GPU / "official_dk" / a / "summary.json")
        for a in ("current", "history")
    }
    report = {
        "n": len(ids),
        "question_groups": len(set(clusters)),
        "metrics": metrics,
        "paired": contrasts,
        "blind": blind,
        "diagnosis_by_evidence_availability": strata,
        "literal_citation_audit": citations,
        "estimated_yuan": sum(v["estimated_yuan"] for v in billing.values()),
        "upper_yuan": sum(v["upper_yuan"] for v in billing.values()),
        "response_versions": {
            a: v["model_response_versions"] for a, v in billing.items()
        },
    }
    data.write_json(GPU / "complete_summary.json", report)
    lines = [
        "# 两组强基线正式结果",
        "",
        "数据为同一开发集 140 个学生情境、92 个当前题号。Q1–Q3 和教学四维使用同一版本 LongTutor 脚本和 DK 裁判。诊断 Macro-F1 固定四个金标类别，空答计漏判。",
        "",
        "| 模型 | Q1 | Q2 | Q3 | 诊断正确 | 诊断 Macro-F1 | 教学四维 | 盲评可用首步 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a, n in zip(
        GROUPS, ("基座", "普通 SFT", "当前题依据 SFT", "历史依据 SFT"), strict=True
    ):
        v = metrics[a]
        four = f"{v['four']:.3f}" if v["four"] is not None else "缺评"
        lines.append(
            f"| {n} | {round(v['Q1'] * len(ids))} | {round(v['Q2'] * len(ids))} | {round(v['Q3'] * len(ids))} | {round(v['official_diagnosis_accuracy'] * len(ids))} | {v['diagnosis']['macro_f1']:.2%} | {four}（{v['content_scored']}题） | {blind[a]['safe']}/140 |"
        )
    delta = contrasts["history_vs_current"]
    df = delta["macro_f1"]
    teach = delta["four"]
    teach_text = (
        f"教学四维在 {teach['paired_n']} 个同题上差 {teach['diff']:+.3f}，95% 区间 [{teach['ci95'][0]:+.3f}, {teach['ci95'][1]:+.3f}]。"
        if teach["paired_n"]
        else "缺少两组均有教学评分的样本。"
    )
    lines += [
        "",
        f"历史依据相对当前题依据，诊断 Macro-F1 差 {df['delta'] * 100:+.2f} 个百分点，按当前题号配对重采样的 95% 区间 [{df['ci95'][0] * 100:+.2f}, {df['ci95'][1] * 100:+.2f}]。"
        + teach_text,
        "",
        "盲评采用冻结的本地 Qwen 对匿名回复评阅，与被评系统同属一个模型家族。可用首步按全 140 个情境计算，要求动作具体且有逐字引文、数学正确、学生可执行、未泄题、历史主张有据。格式异常和图像条件不足均无法取得这一分。单模型盲评只作探索。",
        "",
        f"变换左右顺序的 40 条回复中，双次有效可比 {blind['reverse_agreement']['comparable']} 条，其中首步结论一致 {blind['reverse_agreement']['matched']} 条。独立 Codex 抽核的一致数见评分汇总。DK 预计用量合计 {report['estimated_yuan']:.4f} 元，保守上界 {report['upper_yuan']:.4f} 元。",
        "",
        "[逐题官方对照](official_all_by_id.jsonl) · [匿名首步逐题评分](blind_by_id.jsonl) · [各维度、区间与账本摘要](complete_summary.json)",
    ]
    (GPU / "正式结果.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    summarize()
