"""Measure exact knowledge-tag evidence lost in the induction prompt."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from .attribution import INVENTORY, read_rows, save
from .prepare import timestamp


def matches(history, current):
    def tags(block):
        text = re.search(r"^知识点: (.+)$", block, re.MULTILINE)[1]
        return [s.strip() for s in re.split("[,，]", text)]

    target = tags(current)[-1]
    found = []
    for block in re.split(r"(?m)(?=^\[\d+\]\n)", history):
        if not block.startswith("["):
            continue
        gap = (timestamp(current) - timestamp(block)).total_seconds() / 86400
        if gap > 0 and target in tags(block):
            found.append(
                {
                    "qid": block.split("]", 1)[0][1:],
                    "days": gap,
                    "result": re.search(r"^结果: (.+)$", block, re.MULTILINE)[1],
                }
            )
    return found


def audit(root):
    plan = json.loads((root / "plan.json").read_bytes())
    sources = plan["sources"]
    if plan.get("source_archive", {}).get("kind") == "prefix420":
        detail = []
        for source in sources:
            history, current = source["problem"].split("\n当前题\n")
            detail.append(
                {
                    "case": source["case"],
                    "id": source["id"],
                    "reader_input": matches(history, current),
                }
            )
        save(root / "history_coverage.json", detail)
        return
    index = {r["sample_id"]: r for r in read_rows(INVENTORY)}
    detail = []
    for source in sources:
        row = index[source["id"]]
        generations = json.loads(Path(row["source"]).read_bytes())["generations"]
        hits = [
            g["prompt"]
            for g in generations
            if sha256(g["prompt"].encode()).hexdigest() == row["prompt_sha256"]
            and sha256(g["completion"].encode()).hexdigest() == row["completion_sha256"]
        ]
        if len(hits) != 1:
            raise ValueError("Original rollout did not match uniquely")
        _, public = hits[0].split("### INTERACTION HISTORY\n")
        full, tail = public.split("\n\n### CURRENT QUESTION\n")
        visible, current = source["problem"].split("\n当前题\n")
        if current.strip() != tail.split("\n\n### MEMORY QUERIES\n")[0].strip():
            raise ValueError("Different current question after joining")
        detail.append(
            {
                "case": source["case"],
                "id": source["id"],
                "reader_input": matches(visible, current),
                "reader_history_equals_rollout": visible.removeprefix("历史作答\n")
                == full,
                "original": matches(full, current),
            }
        )
    save(root / "history_coverage.json", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
