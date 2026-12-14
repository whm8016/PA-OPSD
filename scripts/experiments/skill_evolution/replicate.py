"""Check same-user code to prose readout and the reserved order-control test."""

import json
import sys

import numpy as np
from aggregate import clustered, parse, read, root


def rep():
    xs = read(root / "fresh01.json")
    prev = {
        x["uid"]
        for d in ["clock01", "clock02", "clock03", "external01"]
        for x in read(root / (d + ".json"))
    }
    assert len({x["uid"] for x in xs} - prev) == 288
    groups = [x["skill"] for x in xs]
    for x in xs:
        same = [z for z, c in zip(x["history"], x["concepts"]) if c == x["skill"]]
        assert max(z[0] for z in x["history"]) < x["t"]
        assert x["g"] == (1 - max(same)[2] if same else 2)
    counts = {}
    scores = {}
    ref = {}
    for arm in ["random", "outcome", "fixed", "adaptive"]:
        runs = []
        for seed in [42, 314, 2718]:
            data = read(root / "fresh_eval01" / f"{arm}{seed}_kc.json")
            a = parse(xs, data, ref, "a")
            runs.append(a == [x["g"] for x in xs])
        counts[arm] = np.sum(runs, axis=1).tolist()
        scores[arm] = np.mean(runs, axis=0)
    diffs = {}
    for a, b in [
        ("random", "fixed"),
        ("random", "outcome"),
        ("random", "adaptive"),
        ("outcome", "fixed"),
    ]:
        diffs[a + "-" + b] = clustered(scores[a] - scores[b], groups)
    return {"counts": counts, "diffs": diffs}


def prose():
    ref = read(root / "responses01/base_responses.json")
    ids = [x["id"] for x in ref]
    xs = {x["id"]: x for x in read(root / "external01.json")}
    out = {}
    tables = {}
    for tag in [
        "base",
        "inherited",
        "fixed",
        "adaptive",
        "random",
        "fixed_again",
        "random_again",
    ]:
        d = root / (
            "responses01"
            if tag in ["base", "inherited", "fixed", "adaptive"]
            else "reading01"
        )
        y = read(d / (tag + "_responses.json"))
        assert [r["id"] for r in y] == ids
        if not tag.endswith("_again"):
            assert [r["public"] for r in y] == [r["public"] for r in ref]
        loc = {"base": "locked01/base_kc", "inherited": "locked01/evolve2_kc"}.get(
            tag, f"practice_eval01/p_42_{tag.removesuffix('_again')}_3_kc"
        )
        pred = {v["id"]: v["a"] for v in read(root / (loc + ".json"))}
        a = np.array([pred[x] for x in ids])
        g = np.array([xs[x]["g"] for x in ids])
        b = np.array(
            [
                {"上次答对": 0, "上次答错": 1, "没有记录": 2}.get(
                    r["output"].strip().split("\n")[0].strip(), -1
                )
                for r in y
            ]
        )
        assert np.array_equal(b, [r["prediction"] for r in y])
        tables[tag] = (b == g).astype(float)
        out[tag] = {
            "code": int((a == g).sum()),
            "chinese": int((b == g).sum()),
            "by_class": (b == g).reshape(3, 32).sum(1).tolist(),
            "code_missing": int((a[64:] == 2).sum()),
            "invalid": int((b < 0).sum()),
            "agreement": int((a == b).sum()),
            "has_question": sum(r["question"] for r in y),
        }
        if tag.endswith("_again"):
            out[tag]["diff"] = clustered(
                tables[tag] - tables[tag[:-6]], [xs[k]["skill"] for k in ids]
            )
    return out


if __name__ == "__main__":
    for key in sys.argv[1:]:
        obj = {"prose": prose, "rep": rep}[key]()
        (root / (key + ".json")).write_text(json.dumps(obj, indent=1))
        print(key, obj)
