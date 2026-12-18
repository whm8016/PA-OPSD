"""Measure distance to invented citations. Prepare length-matched current-ID intervention."""

import copy
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

from ..harness.cross import fields, unpack
from .features import BRACKET, task
from .pack import FOLDERS, OLD, REP, ROOT, WARM, extract, load, read, sha, write

EXTRA = [
    REP / "joint2718",
    REP / "sft2718",
    REP / "nodemo42",
    OLD / "route",
    ROOT / "grounded_replication_20261216_r2/fixed42",
    WARM / "neutral420",
]


def replacement(qid, history, rng):
    n = len(qid)
    forbidden = {int(h) for h in history} | {int(qid)}
    pool = [
        str(i)
        for i in range(10 ** (n - 1) + 1, min(10**n - 1, 4200))
        if abs(i - int(qid)) >= 3 and not forbidden.intersection([i - 1, i, i + 1])
    ]
    return rng.choice(pool) if pool else None


def stats(rows):
    bad = [r for r in rows if r["absent"]]
    return {
        "n": len(rows),
        "absent": len(bad),
        "adjacent": sum(r["adjacent"] for r in bad),
        "prev": sum(str(int(r["qid"]) - 1) in r["absent"] for r in bad),
        "people": len({r["id"] for r in bad}),
        "questions": len({r["qid"] for r in bad}),
        "adj_people": len({r["id"] for r in bad if r["adjacent"]}),
        "adj_q": len({r["qid"] for r in bad if r["adjacent"]}),
        "not_prior": sum(bool(r["not_prior"]) for r in rows),
        "off_exists": sum(r["off_exists"] for r in rows),
        "backed": sum(r["backed"] for r in rows),
        "backed_adj": sum(r["backed_adj"] for r in rows),
        "visible": sum(bool(r["visible"]) for r in rows),
        "visible_adj": sum(r["visible_adj"] for r in rows),
    }


def run(root, out):
    assert __debug__
    out.mkdir()
    tok = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )

    def ids(pub):
        text = (
            "".join(
                "<|im_start|>" + v["role"] + "\n" + v["content"] + "<|im_end|>\n"
                for v in pub
            )
            + "<|im_start|>assistant\n"
        )
        return tok.encode(text, add_special_tokens=False).ids

    raw = read(ROOT / "gold_evidence_first/inputs_v1/dev_prompts.jsonl")
    pub = read(root / "pack01/public.jsonl")
    rng = random.Random(42)
    prompts = []
    inputs = []
    contexts = []
    for x, v in zip(raw, pub, strict=True):
        current, before = unpack(x)
        now = fields(current)
        q = now["qid"]
        assert q == extract(v["public"])[0] and v["id"] == x["sample_id"]
        hist = list(map(fields, before))
        seen = {h["qid"] for h in hist}
        past = {h["qid"] for h in hist if h["date"] < now["date"]}
        assert all(h["date"] <= now["date"] for h in hist)
        card = list(map(fields, task(v["public"])[1]))
        visible = {h["qid"] for h in card} - {q}
        good = {h["qid"] for h in card if h["result"] == "正确"} - {q}
        assert visible <= past
        contexts.append((q, seen, past, visible, good))
        prompt = ids(v["public"])
        prompts.append(prompt)
        alias = replacement(q, seen, rng)
        if alias is None:
            continue
        clone = copy.deepcopy(v["public"])
        old = clone[1]["content"]
        assert old.startswith("当前题\n[" + q + "]\n")
        clone[1]["content"] = old.replace("[" + q + "]", "[" + alias + "]", 1)
        assert task(clone)[1:] == task(v["public"])[1:]
        tokens = ids(clone)
        assert len(tokens) == len(prompt)
        assert all(
            a == b or (tok.decode([a]).isdigit() and tok.decode([b]).isdigit())
            for a, b in zip(tokens, prompt, strict=True)
        )
        inputs.append(
            {"id": v["id"], "original": q, "replacement": alias, "public": clone}
        )
    write(out / "intervention.jsonl", inputs)
    rows = []
    files = {}
    for d in FOLDERS + EXTRA:
        cfg = load(d / "generate/config.json")
        verified = load(d / "verified.json")
        src = d / "generate/responses.jsonl"
        assert sha(src) == verified["sha256"]
        assert (
            cfg["base_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
            and cfg["greedy"]
            and cfg["max_new_tokens"] == 192
            and cfg["batch_size"] == 4
        )
        assert (
            cfg["adapter_sha256"]
            == verified["adapter"]
            == sha(d / "adapter/adapter_model.safetensors")
        )
        files[d.name] = {
            "source": str(src),
            "hash": sha(src),
            "adapter": verified["adapter"],
        }
        for i, (r, v, p, c) in enumerate(
            zip(read(src), pub, prompts, contexts, strict=True), 1
        ):
            assert (
                r["prompt"] == p
                and r["id"] == v["id"]
                and tok.decode(r["tokens"], skip_special_tokens=True) == r["content"]
            )
            q, seen, past, visible, good = c
            used = set(BRACKET.findall(r["content"])) - {q}
            absent = used - seen
            near = {str(int(q) + k) for k in [-1, 1]}
            backed = bool(used and used <= good)
            rows.append(
                {
                    "i": i,
                    "id": r["id"],
                    "arm": d.name,
                    "group": "first" if d in FOLDERS else "extra",
                    "qid": q,
                    "visible": sorted(visible),
                    "good": sorted(good),
                    "used": sorted(used),
                    "absent": sorted(absent),
                    "not_prior": sorted(used - past),
                    "adjacent": bool(near & absent),
                    "off_exists": bool(used - visible and used <= past),
                    "backed": backed,
                    "backed_adj": backed and bool(near & used),
                    "visible_adj": bool(near & visible),
                }
            )
    assert len({f["adapter"] for f in files.values()}) == 12
    write(out / "audit.jsonl", rows)
    result = {
        "files": files,
        "aliases": len(inputs),
        "seed": 42,
        "executed": False,
        "method": {a: stats([r for r in rows if r["arm"] == a]) for a in files},
    }
    for k in ["first", "extra"]:
        series = [r for r in rows if r["group"] == k]
        result[k] = {
            "all": stats(series),
            "nonempty": stats([r for r in series if r["visible"]]),
            "good": stats([r for r in series if r["good"]]),
            "empty": stats([r for r in series if not r["visible"]]),
        }
        print(k, result[k]["all"], result[k]["good"])
    (out / "summary.json").write_text(json.dumps(result, indent=2), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
