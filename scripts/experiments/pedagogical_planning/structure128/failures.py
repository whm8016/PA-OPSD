"""Audit explicitly mentioned problem numbers. They do not imply correct explanations."""

from collections import Counter
from datetime import datetime
import re, sys, shutil
from .build import LAST, ROOT, ARCH, rows, save, line
from .score import unique
from ..qwen_md.prepare import PRIOR


def inspect(out):
    g = unique(ARCH / "gold.jsonl")
    p = unique(ROOT / "official01/result/pred.jsonl")
    b = unique(ARCH / "base.jsonl")
    meta = {v["id"]: v for v in rows(LAST / "local_only.jsonl")}
    hist = {
        v["id"]: v["hist"] for v in rows(PRIOR / "data01/public.jsonl") if v["id"] in g
    }
    summary = {}
    pattern = re.compile(r"\[(\d+)\]")
    for name, records in [("base", b), ("model", p)]:
        c = Counter()
        with (out / (name + ".jsonl")).open("x", encoding="utf8") as f:
            for k, t in g.items():
                v = records[k]
                gold = t["diagnosis"]
                guess = v["diagnosis"]
                h = hist[k]
                cur = h[-1]

                def before(e):
                    return datetime.fromisoformat(e["time"]) < datetime.fromisoformat(
                        cur["time"]
                    )

                ids = lambda s: set(pattern.findall(s)) - {cur["q"]}
                refs = ids(t["reason"])
                cites = ids(v["reason"])
                earlier = {e["q"] for e in h[:-1] if before(e)}
                ties = {e["q"] for e in h[:-1] if not before(e)} - earlier
                right = {e["q"] for e in h[:-1] if before(e) and e["ok"]}
                if gold == "Transfer Deficit":
                    c["gold"] += 1
                    c["hit"] += guess == gold
                    c["image"] += "image_" in cur["body"]
                    c["gold_earlier_success"] += bool(refs & right)
                    c["gold_tied_reference"] += bool(refs & ties)
                    c["reason_cites_any_old"] += bool(cites & earlier)
                    c["reason_matches_success"] += bool(refs & right & cites)
                    c["reason_absent_id"] += bool(cites - earlier - ties)
                if guess == "Transfer Deficit" and guess != gold:
                    c["fp"] += 1
                if guess == "Transfer Deficit" or gold == "Transfer Deficit":
                    line(
                        f,
                        dict(
                            index=meta[k]["i"],
                            id=k,
                            current=cur,
                            gold=gold,
                            pred=guess,
                            gold_reason=t["reason"],
                            model_reason=v["reason"],
                            earlier_success=sorted(refs & right),
                            tied=sorted(refs & ties),
                            cited=sorted(cites),
                            matched_success=sorted(refs & right & cites),
                            events=[e for e in h[:-1] if e["q"] in refs | cites],
                        ),
                    )
                for j, item in enumerate(t["memory"]):
                    if item["answer"] == "Unknown":
                        c[f"gold_unknown_{j + 1}"] += 1
                    if j < len(v["memory"]) and v["memory"][j]["answer"] == "Unknown":
                        c[f"unknown_{j + 1}"] += 1
        summary[name] = c
    save(out / "failure.json", summary)
    print(summary)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    inspect(out)
