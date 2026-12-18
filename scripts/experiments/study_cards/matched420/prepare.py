"""Rebuild both panels without accessing the sealed split or a scoring service."""

import argparse
import copy
import re
import shutil
from collections import Counter
from pathlib import Path

from ..plan_a import prepare as prep
from ..plan_a import train
from ..plan_a.prepare import ROOT, SOURCE, check, data

INPUTS = ROOT / "plan_a_20261215_r1/inputs"
PRIOR = ROOT / "plan_a_55053_20261215_r1"
BAN = "没有可用的成功例子，直接从这道题开始，绝不提过去。"


def neutralize(example, review):
    check(example["id"] == review["id"], "ID")
    q, p = prep.candidate(example)
    check((q, p) == (review["qid"], review["candidate"]), "history selection")
    result = copy.deepcopy(example)
    if review["note"] == "-" and p is not None:
        check(not review["target"] and (q, p) not in prep.link_map(), "reviewed")
        msg = result["teacher"][1]
        check(msg["content"].endswith(prep.STYLE + BAN), "unexpected intervention")
        msg["content"] = msg["content"].removesuffix(BAN)
    return result


def prepare(out):
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    def prompt(row):
        return encode(
            "".join(
                "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
                for m in row["public"]
            )
            + "<|im_start|>assistant\n"
        )

    out.mkdir(parents=True, exist_ok=False)
    regen = out / "reconstructed"
    prep.prepare(regen)
    original, dev = train.load(INPUTS, "epi420")
    small, _ = train.load(INPUTS, "sft")
    tags = {x["id"]: x["content"] for x in small}
    hashes = data.read_json(INPUTS / "manifest.json")["hashes"]
    for k, h in hashes.items():
        check(
            data.digest(regen / (k + ".jsonl"))
            == data.digest(INPUTS / (k + ".jsonl"))
            == h,
            k,
        )
    raw = data.read_jsonl(SOURCE / "sft_memory_first.jsonl")
    overlap = data.overlaps(raw, data.read_jsonl(SOURCE / data.DEV_PROMPTS))
    check(not any(overlap.values()), "leakage")
    refs = {x["sample_id"]: data.assistant_target(x) for x in raw}
    reviews = {x["id"]: x for x in data.read_jsonl(regen / "review420.jsonl")}
    check(set(refs) == set(reviews) == {x["id"] for x in original}, "roster")
    cfg = data.read_json(PRIOR / "epi420/config.json")
    check([x["id"] for x in original] == cfg["ids"], "order")
    paired, neutral, audit = [], [], []
    for x, roll in zip(
        original, data.read_jsonl(PRIOR / "epi420/rollouts.jsonl"), strict=True
    ):
        key = x["id"]
        check(key == roll["id"] and prompt(x) == roll["prompt"], "student tokens")
        ref = refs[key]
        y = ref["content"]
        check(y.strip() and "<|" not in y and tags.get(key, y) == y, "label")
        t = encode(y)
        check(
            tok.decode(t) == y and len(t) + len(roll["prompt"]) + 1 <= 32768,
            "label tokens",
        )
        row = {k: x[k] for k in ("id", "public", "prediction")}
        paired.append(dict(row, content=y))
        rev = reviews[key]
        z = neutralize(x, rev)
        neutral.append(z)
        hidden = [
            q
            for q in re.findall(r"\[(\d+)\]", y)
            if f"[{q}]" not in x["public"][1]["content"]
        ]
        audit.append(
            {
                "id": key,
                "qid": rev["qid"],
                "past": rev["candidate"],
                "prediction": x["prediction"],
                "old_cite": bool(rev["target"]),
                "changed": x != z,
                "conflict": ref["diagnosis"] != x["prediction"],
                "outside": hidden,
                "tokens": len(t) + 1,
                "shared": key in tags,
            }
        )
    for x, p in zip(
        dev, data.read_jsonl(PRIOR / "epi420/generate/responses.jsonl"), strict=True
    ):
        check(
            (x["id"], x["prediction"], prompt(x))
            == (p["id"], p["prediction"], p["prompt"]),
            "dev token mismatch",
        )
    d = out / "inputs"
    d.mkdir()
    data.write_rows(d / "sft420.jsonl", paired)
    data.write_rows(d / "neutral420.jsonl", neutral)
    shutil.copyfile(regen / "dev.jsonl", d / "dev.jsonl")
    data.write_rows(out / "audit.jsonl", audit)
    summary = {
        k: sum(bool(x[k]) for x in audit)
        for k in ["conflict", "outside", "shared", "changed", "old_cite"]
    }
    summary.update(
        tokens=sum(x["tokens"] for x in audit),
        over192=sum(x["tokens"] > 192 for x in audit),
        max_tokens=max(x["tokens"] for x in audit),
        overlap=overlap,
        altered_by_prediction=dict(
            Counter(x["prediction"] for x in audit if x["changed"])
        ),
        train_prompts=len(original),
        dev_prompts=len(dev),
        first_changes=[i for i, x in enumerate(audit) if x["changed"]][:4],
    )
    data.write_json(out / "checks.json", summary)
    data.write_json(
        d / "manifest.json",
        {
            "packet": prep.PACKET_SHA,
            "hashes": {p.stem: data.digest(p) for p in sorted(d.glob("*.jsonl"))},
        },
    )
    print(summary, data.digest(d / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
