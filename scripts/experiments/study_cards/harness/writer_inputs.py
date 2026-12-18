"""Rebuild any frozen public writer input from deployment messages. Experimental, no reference fields."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from .cross import card, messages, unpack
from .harness import Harness
from .shared_first import shared_first


def variants(engine, prompt):
    public = {"sample_id": prompt["sample_id"], "messages": prompt["messages"][:2]}
    a = engine.old.predict(public)
    d = engine.predict(public)
    assert d["baseline"] == a["prediction"]
    current, _ = unpack(public)
    old, new = card(a), card(d)
    k = "可引用历史"
    e = {**new, k: shared_first(old[k], new[k])}
    reverse = {**new, k: new[k][::-1]}
    for arm, c in zip("ABCDRE", [old, new, old, new, reverse, e], strict=True):
        label = d["prediction"] if arm in "CD" else d["baseline"]
        yield {
            "arm": arm,
            "id": public["sample_id"],
            "prediction": label,
            "public": messages(current, {"prediction": label, "card": c}),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arm", required=True, choices=[*"ABCDRE", "all"])
    args = p.parse_args()
    engine = Harness()
    with (
        threadpool_limits(1),
        args.input.open(encoding="utf8") as source,
        args.output.open("x", encoding="utf8") as f,
    ):
        for line in source:
            for item in variants(engine, json.loads(line)):
                if args.arm in (item["arm"], "all"):
                    print(json.dumps(item, ensure_ascii=False), file=f)
