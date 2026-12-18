"""Use only public chat and ordered candidate strings. No score or model identifier required."""

import hashlib
import json
import sys
from pathlib import Path

from .features import panel
from .pack import load, read, sha, write


def choose(public, texts, models):
    assert texts and all(isinstance(t, str) for t in texts)
    items = list(panel(public, texts))
    tie = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    for v in items:
        v["scores"] = {
            k: sum(w * v["x"][f] for f, w in obj["weights"].items())
            for k, obj in models.items()
        }
        v["scores"].update(rule=0, consensus=v["x"]["consensus"])

    def best(method, guard):
        def key(i):
            v = items[i]
            return v["tier"] if guard else 0, v["scores"][method], tie[i]

        return max(range(len(items)), key=key)

    selections = {k: best(k, False) for k in [*models, "consensus"]}
    selections.update(
        {
            ("main" if k == "rank" else k if k == "rule" else k + "_guard"): best(
                k, True
            )
            for k in items[0]["scores"]
        }
    )
    return selections, items


def run(src, model, out, study):
    assert __debug__
    out.mkdir()
    obj = load(model)
    records = read(src)
    if study:
        pack = load(src.parent / "manifest.json")
        assert (
            pack["dev"] == sha(src)
            and pack["train"] == obj["train"]
            and len(records) == 140
        )
    result = []
    for r in records:
        assert set(r) <= {"id", "public", "texts"}
        texts = r["texts"]
        sel, items = choose(r["public"], texts, obj["models"])
        if study:
            assert len(texts) == 6
            small, _ = choose(r["public"], texts[2:4], obj["models"])
            sel.update({"two_" + k: v + 2 for k, v in small.items()})
        result.append(
            {
                "id": r.get("id"),
                "selection": sel,
                "items": items,
                "content": texts[sel["main"]],
            }
        )
    write(out / "choices.jsonl", result)
    code = {
        p.name: sha(p)
        for p in Path(__file__).parent.glob("*.py")
        if p.stem in {"select", "features", "pack", "fit"}
    }
    lock = {
        "n": len(result),
        "code": code,
        "model": sha(model),
        "input": sha(src),
        "choices": sha(out / "choices.jsonl"),
        "study": study,
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2), "utf8")
    print(lock)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), "--study" in sys.argv)
