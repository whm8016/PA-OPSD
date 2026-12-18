"""Mine only the training observations. Archive all positive counterevidence."""

from pathlib import Path
from collections import defaultdict
import sys
from . import roles
from .extract import dump, read, sha
from .roles import signature


def run(out):
    out.mkdir()
    root = out.parent
    lookup = {(v["q"], v["key"]): v for v in read(root / "fit01/learn.jsonl")}
    R = read(root / "raw02/train.jsonl")
    records = {}
    log = {}
    for mode in ("literal", "pos", "role"):
        support = defaultdict(lambda: defaultdict(set))
        positives = defaultdict(set)
        for t in R:
            q = t["q"]
            for m in t["marks"]:
                r = lookup[(q, m["key"])]
                sign = (
                    m["key"]
                    if mode == "literal"
                    else signature(
                        m["a"], m["op"], m["b"], roles.roles(r["stem"], mode == "pos")
                    )
                )
                if not sign:
                    continue
                if r["label"] == 1:
                    support[sign][q, m["key"]].add(t["i"])
                if r["label"] == 0:
                    positives[sign].add(q + " " + m["key"])
        records[mode] = []
        log[mode] = {}
        for s, seen in support.items():
            eligible = any(len(v) >= 2 for v in seen.values())
            if eligible and not positives[s]:
                records[mode].append(s)
            log[mode][s] = dict(
                eligible=eligible,
                sources={q + " " + k: sorted(v) for (q, k), v in seen.items()},
                opposite=sorted(positives[s]),
            )
    dump(out / "rules.json", records)
    dump(out / "sources.json", log)
    dump(
        out / "lock.json",
        {
            str(f): sha(f)
            for f in [
                Path(__file__),
                Path(roles.__file__),
                root / "角色转移约定.md",
                root / "fit01/learn.jsonl",
                root / "raw02/train.jsonl",
                out / "rules.json",
                out / "sources.json",
            ]
        },
    )
    print(records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
