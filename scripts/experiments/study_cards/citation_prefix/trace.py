"""Check decision and completed-ID fidelity on unchanged sampled train and greedy dev trajectories."""

import re, json, sys
from collections import Counter
from pathlib import Path
from .prepare import (
    OLD,
    BASE,
    REP,
    RAW,
    TOK,
    Tokenizer,
    read,
    sha,
    write,
    candidates,
    digits,
    locate,
)
from ..lesson_rank.pack import ALIGN, extract, fields, load


def measure(s, decode, table, c, query, good, bad):
    pt = locate(s, decode, table, c)
    text = decode(s)
    chosen = (
        "skip"
        if pt is None
        else (
            "right"
            if s[pt["k"]] in pt["pos"]
            else "wrong"
            if s[pt["k"]] in pt["neg"]
            else "other"
        )
    )
    tok = re.search(r"\[(\d+)\]", text)
    old = tok[1] if tok and tok.start() == text.find("[") else None
    result = (
        "incomplete"
        if old is None
        else "current"
        if old == query
        else "eligible_right"
        if c.get(old) == 1
        else "eligible_wrong"
        if c.get(old) == 0
        else "other_right"
        if old in good
        else "other_wrong"
        if old in bad
        else "outside"
    )
    if pt:
        k = pt["k"]
        assert decode(s[:k]) == pt["lexical"] + pt["prefix"]
        for v in set([s[k], *table.values()]):
            assert locate(s[:k] + [v], decode, table, c) == pt
        if result == "eligible_right":
            assert chosen == "right"
    used = set(re.findall(r"\[(\d+)\]", text)) - {query}
    return dict(
        decision=pt,
        digit=chosen,
        completed=old,
        source=result,
        only_success=bool(used and used <= good),
        head=text[:80],
    )


def run(src, out):
    assert __debug__
    out.mkdir()
    tok = Tokenizer.from_file(str(TOK))
    table = digits(lambda t: tok.encode(t, add_special_tokens=False).ids)
    summary = {}
    for split, public, raw in (
        ("train", OLD / "panel01/train.jsonl", RAW),
        ("dev", ALIGN / "panel01/inputs/dev.jsonl", RAW.parent / "dev_prompts.jsonl"),
    ):
        prompts = {r["sample_id"]: r for r in read(raw)}
        selected = read(public)
        assert len(prompts) == len(selected) == (420 if split == "train" else 140)
        meta = []
        for x in selected:
            q, _ = extract(x["public"])
            history = fields(x["public"][1]["content"])[1]["可引用历史"]
            good = {
                v.splitlines()[0][1:-1] for v in history if v.endswith("结果: 正确")
            } - {q}
            bad = (
                {v.splitlines()[0][1:-1] for v in history if v.endswith("结果: 错误")}
                - {q}
                - good
            )
            ids = tok.encode(
                "".join(
                    "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
                    for m in x["public"]
                )
                + "<|im_start|>assistant\n",
                add_special_tokens=False,
            ).ids
            meta.append((ids, candidates(prompts[x["id"]], x["public"]), q, good, bad))
        summary[split] = {}
        for seed, d in [(42, BASE), (314, REP / "joint314"), (2718, REP / "joint2718")]:
            f = d / (
                "rollouts.jsonl" if split == "train" else "generate/responses.jsonl"
            )
            if split == "dev":
                assert sha(f) == load(d / "verified.json")["sha256"]
            mp = {t["id"]: t for t in read(f)}
            outrows = []
            for i, (r, (prompt, c, q, good, bad)) in enumerate(
                zip(selected, meta, strict=True), 1
            ):
                z = mp[r["id"]]
                assert z["prompt"] == prompt and 0 < len(z["tokens"]) <= 192
                if split == "dev":
                    assert tok.decode(z["tokens"]) == z["content"]
                m = measure(z["tokens"], tok.decode, table, c, q, good, bad)
                outrows.append(dict(i=i, q=q, choices=c, **m))
            active = [r for r in outrows if r["decision"]]
            if split == "train":
                for a, b in zip(active, read(src / f"seed{seed}.jsonl"), strict=True):
                    assert a["i"] == b["i"] and a["digit"] == b["chosen"]
            stats = dict(
                n=len(outrows),
                mixed=sum(set(t["choices"].values()) == {0, 1} for t in outrows),
                activated=len(active),
                digit=Counter(t["digit"] for t in active),
                links=Counter(t["digit"] + "/" + t["source"] for t in active),
                only_success=sum(t["only_success"] for t in outrows),
                sha=sha(f),
            )
            summary[split][seed] = stats
            print(split, seed, len(active), stats["links"])
            write(out / f"{split}{seed}.jsonl", outrows)
    summary["code"] = sha(Path(__file__))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
