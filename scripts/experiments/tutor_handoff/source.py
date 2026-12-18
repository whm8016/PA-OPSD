"""Check actual public tokens and every displayed historical timestamp. No secret fields."""

from pathlib import Path
import re, sys, json
from datetime import datetime
from collections import Counter
from tokenizers import Tokenizer
from .pack import G, S, PACK, dump, rows, load, digest, write
from .prepare import METHODS


def split_history(u):
    first, rest = u.split("学情记录\n")
    hist = json.JSONDecoder().raw_decode(rest)[0]

    def parse(s):
        return datetime.fromisoformat(s.split("时间: ")[-1].splitlines()[0])

    date = parse(first)
    seen = hist["可引用历史"]
    gaps = [(date - parse(s)).total_seconds() for s in seen]
    assert all(t > 0 for t in gaps)
    return [s.splitlines()[0] for s in seen], gaps


def cite(t):
    return re.findall(r"\[\d+\]", t)


def run(out):
    out.mkdir()
    root = out.parent
    tok = Path(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tok))
    summary = {"tokenizer": digest(tok)}
    for d in (G, S):
        tr = load(d / "config.json")
        cfg = load(d / "generate/config.json")
        h = digest(d / "adapter/adapter_model.safetensors")
        assert h == cfg["adapter_sha256"] and cfg["base_revision"] == tr["base"]
        summary[d.name] = dict(
            adapter=h,
            base=tr["base"],
            parent=tr["parent"],
            seed=tr["seed"],
            init_seed=tr["init_seed"],
        )
    for tag, d, path in [
        ("train", G, "rollouts"),
        ("public", G, "generate/responses"),
        ("other", S, "generate/responses"),
    ]:
        sources = rows(PACK / ("train.jsonl" if tag == "train" else "public.jsonl"))
        source = {x["id"]: x for x in rows(d / (path + ".jsonl"))}
        assert len(source) == len(sources)
        obs = []
        for i, r in enumerate(sources, 1):
            x = source[r["id"]]
            rendered = (
                "".join(
                    "<|im_start|>" + s["role"] + "\n" + s["content"] + "<|im_end|>\n"
                    for s in r["public"]
                )
                + "<|im_start|>assistant\n"
            )
            assert tokenizer.decode(x["prompt"], skip_special_tokens=False) == rendered
            assert (
                tokenizer.encode(rendered, add_special_tokens=False).ids == x["prompt"]
            )
            ids, gaps = split_history(r["public"][1]["content"])
            obs.append(dict(i=i, ids=ids, gaps=gaps, length=len(x["prompt"])))
        write(out / f"{tag}.jsonl", obs)
        summary[tag] = dict(
            n=len(obs),
            visible=sum(len(z["ids"]) for z in obs),
            max_prompt=max(z["length"] for z in obs),
            min_gap=min(g for o in obs for g in o["gaps"]),
        )
    assert rows(out / "public.jsonl") == rows(out / "other.jsonl")
    texts = {x["hash"]: x for x in rows(root / "prep01/texts.jsonl")}
    stats = {}
    series = []
    for m in METHODS:
        count = Counter()
        for g, t in zip(rows(root / "prep01/plan.jsonl"), obs, strict=True):
            assert g["i"] == t["i"]
            a = texts[g["actions"][m]]["content"]
            b = texts[g["actions"]["full"]]["content"]
            aa, bb = cite(a), cite(b)
            count["same"] += int(aa == bb)
            count["same_present"] += int(aa == bb and bool(aa))
            count["all_visible"] += int(bool(aa) and set(aa) <= set(t["ids"]))
            count["invisible"] += int(bool(set(aa) - set(t["ids"])))
            count["changed_text"] += int(a != b)
            series.append(
                dict(i=g["i"], method=m, cited=aa, same=aa == bb, visible=t["ids"])
            )
        stats[m] = dict(count)
    write(out / "cites.jsonl", series)
    summary["citations"] = stats
    dump(out / "results.json", summary)
    print(summary["citations"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
