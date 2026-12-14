"""Compare the official 420-example classifier with public solved-question pairs."""

import argparse
import math
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import time_boundary as tb

TRANSFER = "Transfer Deficit"
TASKS = {
    "识别": r"判断|辨认|识别|正确的是|错误的是|下列|哪[个项条种]|找出",
    "计算": r"计算|求值|算出|等于|得数|的值|多少|是多少",
    "计数": r"几种|多少种|种不同|多少条|多少个|有几[条个]",
    "比较": r"比较|排序|从小到大|从大到小|大小关系",
    "极值": r"最大|最小|最多|最少|至少|至多|最短|最省",
    "位置": r"第.{0,10}[行列排位]|位置|坐标|方位|方向",
    "解释": r"证明|说明|解释|为什么|理由|一定成立",
    "构造": r"画出|作图|连线|补全|设计|构造|作出",
    "等价": r"等价|相同|相等|等量|变形|改写|换算",
    "逆向": r"反推|倒推|原来|原有|原数|还原|逆推",
    "排除": r"不经过|不能|不包括|不可能|除去|去掉|避开",
    "读图": r"如图|图中|观察图|看图|下图|图上",
    "读表": r"下表|表中|表格|统计表|表内",
    "规律": r"规律|依次|排列|周期|第.{0,4}项",
}


@lru_cache(maxsize=32000)
def item(text):
    meta = tb.fields(text)
    body = re.split(r"\n(?:知识点|时间|结果):", text.split("\n", 1)[1], maxsplit=1)[0]
    body = re.split(r"\n[AＡ][:：]", body, maxsplit=1)[0]
    body = re.sub(r"question_\d+-image_\d+", "插图", body)
    body = re.sub(r"^(单选|多选|填空|判断|解答)[:：]\s*", "", body)
    tags = frozenset(meta["concepts"])
    acts = frozenset(key for key, pattern in TASKS.items() if re.search(pattern, body))
    clauses = [x for x in re.split(r"[，。！？,;；\n]", body) if x.strip(" .．？")]
    ending = "".join(re.findall(r"[\u4e00-\u9fff]+", "，".join(clauses[-2:])))[-40:]
    return meta, tags, acts, tb.grams(body), tb.grams(ending)


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def pair_features(current, history):
    now, tags, asks, grams, ending = item(current)
    solved = []
    for pos, record in enumerate(history, 1):
        past, old_tags, old_asks, old_grams, old_ending = item(record)
        if past["result"] != "正确" or not tags.intersection(old_tags):
            continue
        days = (now["date"] - past["date"]).total_seconds() / 86400
        if days < 0:
            raise ValueError("History begins after the current item")
        word_sim = similarity(grams, old_grams)
        tag_sim = similarity(tags, old_tags)
        # Favor a closely related, recently solved task; ties follow the official order.
        rank = tag_sim + word_sim + 1 / (1 + days)
        solved.append(
            (rank, pos, past, old_tags, old_asks, days, word_sim, tag_sim, old_ending)
        )
    numeric, changes, lexical, evidence = {}, {}, {}, []
    for rank_i, (
        _,
        pos,
        past,
        old_tags,
        old_asks,
        days,
        word_sim,
        tag_sim,
        old_ending,
    ) in enumerate(sorted(solved, key=lambda hit: (hit[0], hit[1]), reverse=True)[:3]):
        weight = 1 / (rank_i + 1)
        added, removed = asks - old_asks, old_asks - asks
        for k, v in {
            "有正确先例": 1,
            "同刻正确先例": days == 0,
            "近一天正确先例": days < 1,
            "距离衰减": 1 / (1 + math.log1p(days)),
            "题面相似": word_sim,
            "标签相似": tag_sim,
            "新知识标签": len(tags - old_tags) / max(1, len(tags)),
            "问法有变化": bool(added or removed),
            "新增要求占比": len(added) / max(1, len(asks)),
            "旧要求消失占比": len(removed) / max(1, len(old_asks)),
            "近期新增要求": bool(added) and days < 1,
        }.items():
            numeric[k] = numeric.get(k, 0) + weight * v
        for key in (
            ["新增/" + a for a in added]
            + ["移除/" + a for a in removed]
            + [a + "→" + b for a in removed for b in added]
        ):
            changes[key] = changes.get(key, 0) + weight
        for direction, tokens in (
            ("现问", ending - old_ending),
            ("曾问", old_ending - ending),
        ):
            for token in tokens:
                key = direction + "/" + "".join(token)
                lexical[key] = lexical.get(key, 0) + weight / math.sqrt(len(tokens))
        evidence.append(
            {
                "position": pos,
                "qid": past["qid"],
                "days": days,
                "added": sorted(added),
                "removed": sorted(removed),
                "old_asks": sorted(old_asks),
                "current_asks": sorted(asks),
            }
        )
    return numeric, numeric | changes, numeric | changes | lexical, evidence


def vector(row):
    current, hist = tb.cc.unpack(row)
    stem = tb.question_history.stem(row)
    base = tb.offline.history_statistics(hist, current)
    numeric, changes, lexical, evidence = pair_features(current, hist)
    return [
        stem,
        *[np.nan if v is None else v for v in base.values()],
        numeric,
        changes,
        lexical,
    ], evidence


def fit(X, y, idx, col, weight):
    model = tb.cc.estimator(("logistic", "base", 0, 1.0), 10, 10)
    model.steps[-1][1].set_params(class_weight="balanced")
    prep = model.steps[0][1]
    if col:
        prep.transformers = [*prep.transformers, ("pair", DictVectorizer(), col)]
        prep.set_params(transformer_weights={"pair": weight})
    return model.fit(X[idx], y[idx])


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    src = tb.offline.SOURCE
    tb.data.verify(src)
    tr = tb.data.read_jsonl(src / "sft_memory_first.jsonl")
    dev = tb.data.read_jsonl(src / tb.data.DEV_PROMPTS)
    if (len(tr), len(dev)) != (420, 140) or any(tb.data.overlaps(tr, dev).values()):
        raise ValueError("Unexpected train/development split")
    ids = [r["sample_id"] for r in [*tr, *dev]]
    assert len(set(ids)) == len(ids)
    y = np.array([tb.data.assistant_target(r)["diagnosis"] for r in tr])
    groups = np.zeros(len(tr), dtype=int)
    for g, component in enumerate(
        tb.components(
            [dict(tb.data.group_metadata(r), index=i) for i, r in enumerate(tr)]
        )
    ):
        for r in component:
            groups[r["index"]] = g
    ix = np.arange(len(tr))
    folds = tb.grouped(groups, y, ix, 5)
    features = [vector(r) for r in [*tr, *dev]]
    X = np.array([f[0] for f in features], dtype=object)
    configs = [(0, 0)] + [
        (col, w) for col in (11, 12, 13) for w in (0.25, 0.5, 1.0, 2.0)
    ]
    rows, oofs, logits = [], [], []
    classes = np.unique(y)
    for col, weight in configs:
        preds = np.empty(len(tr), dtype=object)
        scores = np.zeros((len(tr), len(classes)))
        for a, b in folds:
            fitted = fit(X, y, a, col, weight)
            assert np.array_equal(fitted.classes_, classes)
            scores[b] = fitted.decision_function(X[b])
            preds[b] = classes[scores[b].argmax(axis=1)]
        logits.append(scores)
        s = tb.offline.summary(y.tolist(), preds.tolist())
        t = s["classes"][TRANSFER]
        rows.append(
            {
                "col": col,
                "weight": weight,
                "tp": t["correct"],
                "fp": t["predicted"] - t["correct"],
                "f1": t["f1"],
                "macro": s["macro_f1"],
            }
        )
        oofs.append(preds)
    # Select only among new configurations; report baseline separately even if it wins.
    base = rows[0]

    def ranking(i):
        r = rows[i]
        eligible = r["fp"] <= base["fp"] + 6 and r["macro"] >= base["macro"] - 0.01
        return eligible, r["f1"], r["macro"], -r["fp"]

    chosen = max(range(1, len(rows)), key=ranking)
    offsets = {}
    for arm, n in (("base", 0), ("pair", chosen)):
        for extra in (6, 21):
            trials = []
            for offset in np.arange(0, 1.51, 0.1):
                adjusted = logits[n] + offset * (classes == TRANSFER)
                label = classes[adjusted.argmax(axis=1)]
                tp = int(np.sum((label == TRANSFER) & (y == TRANSFER)))
                fp = int(np.sum((label == TRANSFER) & (y != TRANSFER)))
                if fp <= base["fp"] + extra:
                    trials.append((tp, -fp, -float(offset)))
            if trials:
                tp, neg_fp, neg_offset = max(trials)
                offsets[f"{arm}_budget{extra}"] = {
                    "arm": arm,
                    "offset": -neg_offset,
                    "tp": tp,
                    "fp": -neg_fp,
                }
    tb.data.write_json(
        out / "selection.json",
        {
            "seed": 42,
            "configs": rows,
            "chosen": chosen,
            "eligible": ranking(chosen)[0],
            "recall_offsets": offsets,
            "script_sha256": tb.data.digest(Path(__file__)),
        },
    )
    tb.data.write_rows(
        out / "oof.jsonl",
        [
            {
                "id": ids[i],
                "group": int(groups[i]),
                "fold": f,
                "gold": y[i],
                "predictions": [p[i] for p in oofs],
                "transfer_margins": {
                    arm: float(
                        logits[n][i, classes == TRANSFER].item()
                        - logits[n][i, classes != TRANSFER].max()
                    )
                    for arm, n in (("base", 0), ("pair", chosen))
                },
            }
            for f, (_, b) in enumerate(folds)
            for i in b
        ],
    )
    pred = {}
    for name, n in (("base", 0), ("pair", chosen)):
        model = fit(X, y, ix, *configs[n])
        joblib.dump(model, out / (name + ".joblib"))
        pred[name] = model.predict(X[len(tr) :]).tolist()
        for key, setting in offsets.items():
            if setting["arm"] == name:
                scores = model.decision_function(X[len(tr) :]) + setting["offset"] * (
                    classes == TRANSFER
                )
                pred[key] = classes[scores.argmax(axis=1)].tolist()
    blinded = [
        {
            "id": r["sample_id"],
            "base": pred["base"][i],
            "pair": pred["pair"][i],
            "evidence": features[len(tr) + i][1],
            "operating_points": {k: p[i] for k, p in pred.items() if k in offsets},
        }
        for i, r in enumerate(dev)
    ]
    tb.data.write_rows(out / "predictions.jsonl", blinded)
    archive = {
        r["sample_id"]: r["predictions"]["both"]
        for r in tb.data.read_jsonl(tb.ORIGINAL)
    }
    assert all(r["base"] == archive[r["id"]] for r in blinded)
    refs = {
        r["sample_id"]: r["target"]["diagnosis"]
        for r in tb.data.read_jsonl(src / tb.data.DEV_REFERENCES)
    }
    gold = [refs[r["id"]] for r in blinded]
    qids = [tb.data.group_metadata(r)["qid"] for r in dev]
    tb.data.write_rows(
        out / "paired.jsonl",
        [dict(r, gold=g, qid=q) for r, g, q in zip(blinded, gold, qids, strict=True)],
    )
    tb.data.write_json(
        out / "summary.json",
        {
            "scores": {k: tb.offline.summary(gold, p) for k, p in pred.items()},
            "paired": tb.baseline_summary.paired_delta(
                qids, gold, pred["base"], pred["pair"]
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    with threadpool_limits(limits=1):
        run(p.parse_args().out)
