"""Separate training pairs and anonymous public candidate texts from evaluation files."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

from ..grounded_opd.align import fields
from ..harness.cross_queue import load, read, sha

ROOT = Path("outputs/pa_opsd")
ALIGN = ROOT / "evidence_align_20261216_r1"
OLD = ROOT / "grounded_opd_bupt_20261215_r1"
REP = ROOT / "grounded_replication_20261216_r1"
WARM = ROOT / "warm420_bupt_20261215_r1"
FOLDERS = [
    OLD / "uniform",
    WARM / "sft420",
    REP / "joint314",
    REP / "sft314",
    ALIGN / "repair",
    ALIGN / "paired",
]
TRAIN = [
    OLD / "uniform",
    OLD / "route",
    REP / "joint314",
    REP / "joint2718",
    ALIGN / "repair",
    ALIGN / "paired",
]
NAMES = [x.name for x in FOLDERS]
PARENT = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"


def write(path, rows):
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def extract(public):
    head, card, end = fields(public[1]["content"])
    qid = head.splitlines()[1][1:-1]
    stamp = lambda v: v.split("\n时间: ")[1].splitlines()[0]
    assert all(stamp(r) < stamp(head) for r in card["可引用历史"])
    return qid, end


def pack(out):
    assert __debug__
    out.mkdir()
    tok = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )

    def ids(x):
        s = (
            "".join(
                "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
                for m in x
            )
            + "<|im_start|>assistant\n"
        )
        return tok.encode(s, add_special_tokens=False).ids

    src = ALIGN / "panel01/inputs"
    assert (
        sha(src / "manifest.json")
        == "38621e9b2813a16ad89723948519c979c69026e6417cfff6aabdc37022da0736"
    )
    for k, v in load(src / "manifest.json")["hashes"].items():
        assert sha(src / (k + ".jsonl")) == v
    train = read(src / "sft420.jsonl")
    dev = read(src / "dev.jsonl")
    assert len(train) == 420 and len(dev) == 140
    sets = []
    for split in (train, dev):
        people = {r["id"].split("||")[0] for r in split}
        questions = {extract(r["public"])[0] for r in split}
        assert len(people) == len(split)
        sets.append((people, questions))
    assert all(not a & b for a, b in zip(*sets, strict=True))
    trainids = {x["id"]: ids(x["public"]) for x in train}
    evidence = {}
    for d in set(FOLDERS + TRAIN):
        cfg = load(d / "config.json")
        v = load(d / "verified.json")
        assert (
            cfg["parent"] == PARENT
            and v["updates"] == 105
            and set(cfg["ids"]) == set(trainids)
        )
        assert v["adapter"] == sha(d / "adapter/adapter_model.safetensors")
        evidence[d.name] = {"adapter": v["adapter"]}
    drafts = {k: {} for k in trainids}
    for d in TRAIN:
        f = d / "rollouts.jsonl"
        evidence[d.name]["rollouts"] = sha(f)
        logs = read(f)
        assert len(logs) == 420 and {x["id"] for x in logs} == set(trainids)
        for z in logs:
            assert (
                z["prompt"] == trainids[z["id"]]
                and z["kl_gradient"]
                and len(z["tokens"]) <= 192
            )
            assert tok.decode(z["tokens"], skip_special_tokens=False) == z["response"]
            text = tok.decode(z["tokens"], skip_special_tokens=True)
            drafts[z["id"]].setdefault(text, []).append(d.name)
    bundle = []
    for x in train:
        texts = list(drafts[x["id"]])
        assert len(texts) > 0
        bundle.append(
            {
                "id": x["id"],
                "public": x["public"],
                "reference": x["content"],
                "texts": texts,
            }
        )
    write(out / "train.jsonl", bundle)
    write(
        out / "sources.jsonl",
        [{"id": k, "sources": list(d.values())} for k, d in drafts.items()],
    )
    rows = [{"id": r["id"], "public": r["public"], "texts": []} for r in dev]
    prompt = [ids(x["public"]) for x in dev]
    for d in FOLDERS:
        cfg = load(d / "generate/config.json")
        assert cfg["base_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
        assert cfg["greedy"] and cfg["batch_size"] == 4 and cfg["max_new_tokens"] == 192
        f = d / "generate/responses.jsonl"
        assert sha(f) == load(d / "verified.json")["sha256"]
        evidence[d.name]["dev"] = sha(f)
        for x, v, p, z in zip(rows, dev, prompt, read(f), strict=True):
            assert (
                z["id"] == x["id"]
                and p == z["prompt"]
                and z["prediction"] == v["prediction"]
            )
            assert tok.decode(z["tokens"], skip_special_tokens=True) == z["content"]
            x["texts"].append(z["content"])
    write(out / "public.jsonl", rows)
    info = {
        "sources": evidence,
        "names": NAMES,
        "train": sha(out / "train.jsonl"),
        "dev": sha(out / "public.jsonl"),
        "drafts": sum(len(x["texts"]) for x in bundle),
        "questions": [len(q) for _, q in sets],
    }
    (out / "manifest.json").write_text(json.dumps(info, indent=2), "utf8")
    print(info["questions"], info["drafts"], NAMES)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
