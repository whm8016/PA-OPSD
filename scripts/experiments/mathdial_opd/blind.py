"""Prepare a paired, anonymous human review of next tutor utterances."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from .data import SEED, read_jsonl, save, write_rows
from .score import load_run


def main():
    p = argparse.ArgumentParser()
    for key in ("data", "run_b", "run_d", "out"):
        p.add_argument("--" + key.replace("_", "-"), required=True, type=Path)
    a = p.parse_args()
    if a.run_b.resolve() == a.run_d.resolve():
        raise ValueError("blind comparison requires two different runs")
    manifest = json.loads((a.data / "manifest.json").read_text(encoding="utf8"))[
        "files"
    ]
    for name in ("dev", "blind"):
        actual = hashlib.sha256((a.data / f"{name}.jsonl").read_bytes()).hexdigest()
        if actual != manifest[name]["sha256"]:
            raise ValueError(f"{name} hash mismatch")
    dev = read_jsonl(a.data / "dev.jsonl")
    dev_rows = {r["id"]: r for r in dev}
    indexed = {
        label: load_run(folder, dev, manifest["dev"]["sha256"])
        for label, folder in (("B", a.run_b), ("D", a.run_d))
    }
    rng = random.Random(SEED)
    cases, key = [], []
    for r in read_jsonl(a.data / "blind.jsonl"):
        if r != dev_rows.get(r["id"]):
            raise ValueError("blind input differs from deployment input")
        order = ["B", "D"]
        rng.shuffle(order)
        texts = [indexed[k].get(r["id"], {}).get("reply", "") for k in order]
        cases.append(
            {
                "id": r["id"],
                "question": r["question"],
                "initial_work": r["mistake"],
                "history": r["history"],
                "left": texts[0],
                "right": texts[1],
                "targets_current_error": "",
                "actionable": "",
                "avoids_premature_answer": "",
            }
        )
        key.append({"id": r["id"], "left": order[0], "right": order[1]})
    a.out.mkdir(parents=True, exist_ok=False)
    write_rows(a.out / "review.jsonl", cases)
    write_rows(a.out / "key.jsonl", key)
    save(
        a.out / "runs.json",
        {
            k: {
                "path": str(path),
                "adapter": json.loads((path / "start.json").read_text(encoding="utf8"))[
                    "adapter"
                ],
            }
            for k, path in (("B", a.run_b), ("D", a.run_d))
        },
    )


if __name__ == "__main__":
    main()
