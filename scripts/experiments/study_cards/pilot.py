"""Prepare outcome-blind evidence cards, then join labels in a separate command."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts.experiments.action_pilot.run import REPRO, SPLIT, history_key
from scripts.experiments.diagnoser_evidence.evidence import fields

TARGETS = {"1121": "极值", "1120": "四数和"}
# Reviewed from public question text. Only an explicit question ID can match.
GROUPS = {
    "极值": {"1121", "2422", "2425", "2430", "3647", "4936"},
    "余数界限": {"1119"},
    "正向四量关系": {"1122", "2290", "2426"},
    "逆求除数": {"1118", "2429", "2287"},
    "求商和余数": {"1117", "2331"},
    "四数和": {"1120", "2431"},
    "两数和": {"2288", "2424"},
}
FAMILY = {qid: group for group, qids in GROUPS.items() for qid in qids}
PARTS = {"1121": ("余数界限", "正向四量关系"), "1120": ("两数和", "正向四量关系")}


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def card(sample):
    current = fields(sample["question_info"])
    qid = current["qid"]
    family = TARGETS[qid]
    records = []
    ties = 0
    for position, text in enumerate(sample["history_info"], 1):
        past = fields(text)
        if past["date"] is None or past["date"] > current["date"]:
            raise ValueError("Missing or future history timestamp")
        if past["date"] == current["date"]:
            ties += 1
            continue
        if past["qid"] in FAMILY and past["result"] in {"正确", "错误"}:
            records.append({
                "pos": position, "qid": past["qid"], "family": FAMILY[past["qid"]],
                "right": past["result"] == "正确", "text": text, "day": past["date"].date().isoformat(),
                "days": (current["date"] - past["date"]).total_seconds() / 86400,
            })
    records.sort(key=lambda x: (x["days"], -x["pos"]))
    same = [r for r in records if r["family"] == family]
    parts = PARTS[qid]
    passed = {r["family"] for r in records if r["right"]}
    signals = {}
    # Conservative observable patterns, not mutually exclusive clinical diagnoses.
    if (len({r["qid"] for r in same if r["right"]}) >= 2 and same[0]["days"] > 4
            and all(r["right"] for r in same if r["days"] == same[0]["days"])):
        signals["R"] = [r["pos"] for r in same if r["right"]]
    for part in parts:
        failed = [r for r in records if r["family"] == part and not r["right"]]
        if len({r["qid"] for r in failed}) >= 2 and len({r["day"] for r in failed}) >= 2 and part not in passed:
            signals.setdefault("C", []).extend(r["pos"] for r in failed)
    if set(parts) <= passed:
        signals["P"] = [next(r["pos"] for r in records if r["family"] == p and r["right"]) for p in parts]
    direct = [r for r in records if r["family"] == "正向四量关系" and r["right"]]
    changed = [r for r in same if not r["right"]]
    for variant in changed:
        earlier = next((r for r in direct if r["days"] > variant["days"]), None)
        if earlier:
            signals["T"] = [earlier["pos"], variant["pos"]]
            break
    return {
        "id": history_key(sample), "qid": qid, "current": sample["question_info"],
        "prior_n": len(sample["history_info"]) - ties, "excluded_ties": ties,
        "records": records, "signals": signals,
    }


def prepare(out):
    ids = set(json.loads((SPLIT / "split_manifest.json").read_text(encoding="utf-8"))["ids"]["train"])
    cards = [card(r) for r in rows(REPRO / "gold_inputs.jsonl")
             if history_key(r) in ids and fields(r["question_info"])["qid"] in TARGETS]
    assert len({c["id"] for c in cards}) == len(cards) == 24
    out.mkdir(parents=True, exist_ok=False)
    save(out / "cards.json", cards)
    save(out / "lock.json", {
        "cards": digest(out / "cards.json"), "script": digest(Path(__file__)),
        "source": digest(REPRO / "gold_inputs.jsonl"), "split": digest(SPLIT / "split_manifest.json"),
        "sample_ids": [c["id"] for c in cards], "target_families": TARGETS,
        "reviewed_ids": FAMILY, "parts": PARTS, "seed": None, "training_steps": 0,
    })


def reveal(out):
    lock = json.loads((out / "lock.json").read_text(encoding="utf-8"))
    if digest(out / "cards.json") != lock["cards"] or digest(Path(__file__)) != lock["script"]:
        raise ValueError("Cards or rules changed after freeze")
    readout_lock = json.loads((out / "readout_lock.json").read_text(encoding="utf-8"))
    for name in ("学情卡.md", "blind_readout.json"):
        if digest(out / name) != readout_lock[name]:
            raise ValueError("Readout changed after freeze")
    if digest(Path(__file__).with_name("readout.py")) != readout_lock["script"]:
        raise ValueError("Readout code changed after freeze")
    cards = json.loads((out / "cards.json").read_text(encoding="utf-8"))
    gold = {r["sample_id"]: r["teacher_privileged"]["gold_reference"]["diagnosis"]
            for r in rows(SPLIT / "development/train.jsonl")}
    result = [{"id": c["id"], "qid": c["qid"], "gold": gold[c["id"]], "signals": list(c["signals"])}
              for c in cards]
    with (out / "revealed.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(Counter((r["qid"], "".join(r["signals"]) or "none") for r in result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "reveal"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else reveal)(args.out)
