"""CPU-only audit of the fixed-prefix historical-outcome probe. No free generation."""
from collections import Counter, defaultdict
from datetime import datetime
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "outputs/pa_opsd/sft_foundation23_20261223_r1/transfer01/M/train.jsonl"
PUBLIC_SHA = "fd995a451f748a8b17c385caee2168118ff2442d647f951f622c520fe99d7b84"
EVIDENCE = ROOT / "outputs/pa_opsd/harness_rank_20261223_r1/final_audit01/train.jsonl"
EVIDENCE_SHA = "fba6e50e3ea87390732076b30661999bcfd362fe5334b18a389719aa09a79afe"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def bind(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def compare_logits(values):
    assert len(values) == 2 and all(math.isfinite(x) for x in values)
    return values[0] - values[1]


def key(x):
    return (x["index"], x["pos"])


def load_arm(arm, folder, fit, cases, digest, rows, weight, base, panel, labels):
    from scripts.experiments.tutor_evolve20.lesson import prompt, encode
    receipt = read(folder / "done.json")
    expected = dict(arm=arm, adapter=weight, base=base, n=128, events=450,
                    panel=panel, api=0, updates=0, frozen=True, seed=42,
                    labels=labels, script=digest(Path(__file__).with_name("probe.py")),
                    scores=digest(folder / "scores.jsonl"), prompts=digest(folder / "prompts.json"))
    assert all(receipt[k] == v for k, v in expected.items())
    assert receipt["fit"] in ({PUBLIC_SHA, digest(fit)} if arm == "B" else {digest(fit)})
    if (folder.parent / "config.json").exists():
        hashes = read(folder.parent / "config.json")["files"]
        assert hashes["fit.jsonl"] == receipt["fit"] and hashes["probe.py"] == receipt["script"]
        transfer = read(folder.parent / "transfer.json")
        assert transfer["sha"] == digest(folder.parent / "return.tgz")
    saved = read(folder / "prompts.json")
    outputs = rows(folder / "scores.jsonl")
    logits = {key(z):z for z in outputs}
    assert len(outputs) == len(logits) == 450
    seen = set()
    replay = {}
    for chat, test in cases(rows(fit), arm):
        uid = key(test)
        x = logits[uid]
        assert uid not in replay and all(x[k] == v for k, v in test.items())
        h = test["chat_hash"]
        if h not in seen:
            assert saved[h] == prompt(chat)
            seen.add(h)
        prefix = test["prefix"]
        ss = encode(prefix)
        for word, label in zip("对错", labels, strict=True):
            assert encode(prefix + word) == ss + [label]
        seq = saved[h] + ss
        assert x["length"] == len(seq) < 32768 and x["tokens"] == bind(seq)
        replay[uid] = compare_logits(x["logits"])
    assert seen == set(saved) and replay.keys() == logits.keys()
    return receipt, replay


def card_rows(fit, cases, rows):
    """Recheck source positions and mark same-second events separately."""
    links = {x["id"]:x["needed"] for x in rows(EVIDENCE)}
    public = rows(PUBLIC)
    data = rows(fit)
    assert len(links) == 420 and len(public) == len(data) == 128
    for x, y in zip(public, data, strict=True):
        assert all(x[k] == y[k] for k in ("id", "prediction", "public"))
    tests = {}
    for chat, event in cases(data, "B"):
        head, tail = chat[1]["content"].split("学情记录\n")
        card = json.loads(tail.splitlines()[0])
        old = card["可引用历史"][event["pos"] - 1]
        def stamp(s):
            return datetime.fromisoformat(s.rsplit("时间: ",1)[1].splitlines()[0])
        lag = (stamp(head) - stamp(old)).total_seconds()
        assert lag >= 0 and (lag == 0) == (event["source"] in card["与当前题同刻的历史位置"])
        assert 1 <= event["source"] <= 199
        assert not (Counter(links[event["id"]]) - Counter(card["可引用历史"]))
        assert key(event) not in tests
        annotated = old in links[event["id"]]
        extra = ""
        if "teachers" in data[event["index"]-1]:
            notes = data[event["index"]-1]["teachers"]["E"][1]["content"]
            assert notes.startswith(chat[1]["content"] + "\n教师备课（不照抄）\n")
            extra = notes[len(chat[1]["content"]):]
        needle = f'学情依据：可引用历史第{event["pos"]}条{event["old"]}'
        direct = needle + ("，当次作答正确。" if event["right"] else "，当次作答错误。")
        if extra:
            assert (needle in extra) == annotated
            if annotated:
                assert (direct in extra) ^ ((needle + "的选项缺少可区分信息") in extra)
        tests[key(event)] = dict(event, same_second=lag == 0, annotated=annotated,
                                 note_repeats_outcome=direct in extra)
    assert len(tests) == 450 and sum(x["same_second"] for x in tests.values()) == 60
    assert sum(x["annotated"] for x in tests.values()) == 115
    return tests


def arm_stats(data, arm):
    def summarize(group):
        counts = Counter((x[arm] > 0) - (x[arm] < 0) for x in group)
        return dict(n=len(group), prefer_right=counts[1], prefer_wrong=counts[-1], tie=counts[0])
    yes = summarize([x for x in data if x["right"]])
    no = summarize([x for x in data if not x["right"]])
    ok = yes["prefer_right"] + no["prefer_wrong"]
    by_id = defaultdict(list)
    for x in data:
        by_id[x["index"]].append(x[arm] * (1 if x["right"] else -1))
    return dict(events=len(data), people=len(by_id), right=yes, wrong=no,
                strict_hits=ok, strict_accuracy=ok / len(data),
                balanced_accuracy=(yes["prefer_right"]/yes["n"] + no["prefer_wrong"]/no["n"])/2
                if yes["n"] and no["n"] else None,
                student_mean_accuracy=mean(mean(v > 0 for v in ms) for ms in by_id.values()),
                people_all_hit=sum(min(ms) > 0 for ms in by_id.values()),
                signed_margin=mean(x[arm] * (1 if x["right"] else -1) for x in data))


def paired(data, arms):
    by_pair = defaultdict(lambda: defaultdict(list))
    for x in data:
        if x["unique"]:
            by_pair[(x["current"], x["old"])][x["right"]].append(x)
    pairs = []
    for (now, old), bucket in sorted(by_pair.items()):
        for a in bucket[True]:
            for b in bucket[False]:
                assert a["id"] != b["id"]
                rec = dict(current=now, old=old, right_i=a["index"], right_pos=a["pos"],
                           wrong_i=b["index"], wrong_pos=b["pos"],
                           same_diagnosis=a["diagnosis"] == b["diagnosis"])
                for arm in arms:
                    rec[arm+"_gap"] = a[arm] - b[arm]
                    rec[arm+"_both"] = a[arm] > 0 > b[arm]
                pairs.append(rec)
    return pairs


def pair_stats(group, arms):
    return dict(n=len(group), people=len({x[k] for x in group for k in ("right_i","wrong_i")}),
                unique_pairs=len({(x["current"],x["old"]) for x in group}),
                **{a:dict(ordered=sum(x[a+"_gap"] > 0 for x in group),
                          tie=sum(x[a+"_gap"] == 0 for x in group),
                          both=sum(x[a+"_both"] for x in group),
                          mean_gap=mean(x[a+"_gap"] for x in group)) for a in arms})


def csvout(path, rs):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def audit(a, cases, digest, rows, write, weight, base, panel, labels):
    assert __debug__ and digest(PUBLIC) == PUBLIC_SHA and digest(EVIDENCE) == EVIDENCE_SHA
    arms = {1:"B", 2:"BE"}[len(a.compare)]
    config = dict(arms=arms, sources=[str(x) for x in a.compare], fit=str(a.fit),
                  fit_sha=digest(a.fit), public=PUBLIC_SHA, evidence=EVIDENCE_SHA,
                  script=digest(Path(__file__)), api=0, gpu=0)
    write(a.out/"config.json", config)
    ts = card_rows(a.fit, cases, rows)
    receipts = {}
    for arm, folder in zip(arms, a.compare, strict=True):
        receipt, replay = load_arm(arm, folder, a.fit, cases, digest, rows, weight, base, panel, labels)
        assert ts.keys() == replay.keys()
        receipts[arm] = receipt
        for k, margin in replay.items():
            ts[k][arm] = margin
    data = list(ts.values())
    comparisons = paired(data, arms)
    same = [p for p in comparisons if p["same_diagnosis"]]
    assert len(comparisons) == 38 and len(same) == 24
    csvout(a.out/"events.csv", data)
    csvout(a.out/"pairs.csv", comparisons)
    summary = {}
    subsets = [("all", data), ("strictly_earlier", [x for x in data if not x["same_second"]]),
               ("same_second", [x for x in data if x["same_second"]]),
               ("annotated", [x for x in data if x["annotated"]]),
               ("other", [x for x in data if not x["annotated"]])]
    if arms == "BE":
        repeats = [x for x in data if x["note_repeats_outcome"]]
        assert len(repeats) == 112
        subsets.extend([("repeated", repeats), ("not_repeated", [x for x in data if not x["note_repeats_outcome"]])])
    for name, subset in subsets:
        summary[name] = {arm:arm_stats(subset, arm) for arm in arms}
        if arms == "BE":
            counts = Counter()
            for x in subset:
                s = 1 if x["right"] else -1
                outcomes = ["hit" if x[k]*s > 0 else "miss" if x[k]*s < 0 else "tie" for k in arms]
                counts["_to_".join(outcomes)] += 1
            summary[name]["transitions"] = counts
    verified = dict(arms=arms, updates=0, api=0, events=450, n=128, receipts=receipts, summary=summary,
                    pairs=pair_stats(comparisons, arms), same_diagnosis=pair_stats(same, arms),
                    files={p.name:digest(p) for p in a.out.glob("*.csv")},
                    interpretation="Next-token logit(对) minus logit(错) under a fixed probe prefix. "
                    "Ties are not hits. Events and pairs share students. Other visible facts can differ. "
                    "This does not measure voluntary recall, free generation, training gain, or Content.")
    write(a.out/"verified.json", verified)
    print(json.dumps(dict(total=summary["all"], pairs=verified["pairs"], same=verified["same_diagnosis"]), ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    import probe
    parser = argparse.ArgumentParser(description="Verify the public arm separately before E is ready.")
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.fit = PUBLIC
    args.compare = [args.public]
    args.out.mkdir(parents=True, exist_ok=False)
    audit(args, probe.cases, probe.digest, probe.rows, probe.write,
          probe.WEIGHT, probe.BASE, probe.PANEL, probe.LABELS)
