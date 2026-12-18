"""Order audit. A student contributes one paired observation, including ties."""

import json
import sys
from pathlib import Path

import numpy as np

from .audit import paired
from .cross_analysis import dump, flip, read


def endpoints(x):
    b, r = x["B"], x["R"]
    assert b["records"] == r["records"][::-1] and b["prediction"] == r["prediction"]
    ids = b["visible"]
    if len(ids) < 2 or ids[0] == ids[-1] or x["qid"] in (ids[0], ids[-1]):
        return None
    f, l = ids[0], ids[-1]
    first = [int(f in b["used"]), int(l in r["used"])]
    last = [int(f in r["used"]), int(l in b["used"])]
    ref = [int(q in x["refs"]) for q in [f, l]]
    return {
        "id": x["id"],
        "qid": x["qid"],
        "i": x["i"],
        "first": first,
        "last": last,
        "ref": ref,
        "ends": [f, l],
        "all_correct": all(s.endswith("结果: 正确") for s in b["records"]),
        "status_change": (
            b["records"][0].endswith("正确") != b["records"][-1].endswith("正确")
        ),
        "strict": x["strict"],
        "length": len(ids),
        "multi": x["B"]["used"] != x["R"]["used"],
    }


def effect(records, ref=False):
    scale = 1 if ref else 2

    def val(x, key):
        return x[key][x["ref"].index(1)] if ref else sum(x[key])

    after = np.array([val(x, "first") for x in records])
    before = np.array([val(x, "last") for x in records])
    result = paired(records, before, after)
    result.update(
        first=int(after.sum()),
        last=int(before.sum()),
        denom=len(records) * scale,
        changed=sum(x["multi"] for x in records),
        flip_p=flip([x["qid"] for x in records], after - before),
        ties=int((after == before).sum()),
    )
    result["ci"] = [v / scale for v in result["ci"]]
    result["delta"] /= scale
    return result


def run(analysis):
    rows = read(analysis / "paired.jsonl")
    ends = [v for x in rows if (v := endpoints(x)) is not None]
    groups = {
        "all": ends,
        "success": [v for v in ends if v["all_correct"]],
        "strict_success": [v for v in ends if v["all_correct"] and v["strict"]],
        "contrast": [v for v in ends if v["status_change"]],
        "reference": [v for v in ends if sum(v["ref"]) == 1],
        "success_reference": [
            v for v in ends if v["all_correct"] and sum(v["ref"]) == 1
        ],
    }
    out = {k: effect(a, k.endswith("reference")) for k, a in groups.items() if a}
    dump(analysis / "endpoints.jsonl", ends)
    (analysis / "order.json").write_text(json.dumps(out, indent=2), "utf8")
    print(out["success"], out["reference"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
