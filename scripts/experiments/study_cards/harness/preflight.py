"""Count semantic comparisons only. No network client, scoring or generation."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def main(out):
    previous = Path("outputs/pa_opsd/harness_memory_20261216_r4/paired.jsonl")
    read = lambda p: [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]
    rows = read(previous)[-140:]
    cli = read(Path("outputs/pa_opsd/harness_cli_20261216_r1/out.jsonl"))
    out.mkdir(exist_ok=False, parents=True)
    req = Counter()
    people = set()
    records = []
    for r, p in zip(rows, cli, strict=True):
        assert p["id"] == r["id"] and [m["answer"] for m in p["memory"]] == r["after"]
        for j in range(3):
            changed = r["before"][j] != r["after"][j]
            if changed:
                people.add(p["id"])
            for k in ["before", "after"]:
                ans = r[k][j]
                if " ".join(ans.split()) == " ".join(r["ref"][j].split()):
                    mode = "exact"
                elif not ans.strip():
                    mode = "empty"
                else:
                    mode = "semantic"
                req["all_" + mode] += 1
                if changed:
                    req[f"changed_Q{j + 1}_{mode}"] += 1
                records.append(
                    {
                        "id": r["id"],
                        "question": j + 1,
                        "arm": k,
                        "changed": changed,
                        "mode": mode,
                    }
                )
    assert len(records) == 840
    (out / "comparisons.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    result = {
        "counts": req,
        "changed_people": len(people),
        "denominator_per_arm": 420,
        "judge_calls": 0,
        "source_sha256": hashlib.sha256(previous.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "config.json").write_text(json.dumps(result, indent=2))
    (out / "status").write_text("complete")
    print(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
