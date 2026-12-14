"""Matched comparisons across three orders of the same 144 training students."""

import json

import numpy as np
from aggregate import cases, clustered, read, root


def practice():
    kc = read(root / "external01.json")
    xs = read(root / "data03/final.json")
    groups = [[x["k"] for x in xs], [x["skill"] for x in kc]]
    data = root / "practice_eval01"
    perf = {}
    for mode in ["adaptive", "fixed", "random"]:
        runs = []
        for seed in [42, 314, 2718]:
            name = f"p_{seed}_{mode}_3"
            x = read(data / (name + ".json"))
            y = read(data / (name + "_kc.json"))
            assert [v["id"] for v in x] == [a["id"] for b in xs for a in cases(b)]
            assert [v["id"] for v in y] == [a["id"] for a in kc]
            runs.append(
                [
                    np.array([v["a"] == v["g"] for v in x]).reshape(-1, 6).all(1),
                    np.array([v["a"] == v["g"] for v in y]),
                ]
            )
        perf[mode] = [np.mean(v, axis=0) for v in zip(*runs, strict=True)]
    result = {k: [round(100 * float(x.mean()), 3) for x in v] for k, v in perf.items()}
    for a, b in [("adaptive", "fixed"), ("adaptive", "random"), ("random", "fixed")]:
        result[a + "-" + b] = [
            clustered(x - y, g)
            for x, y, g in zip(perf[a], perf[b], groups, strict=True)
        ]
    return result


def response():
    data = root / "responses01"
    kc = read(root / "external01.json")
    xs = [x for g in (0, 1, 2) for x in [z for z in kc if z["g"] == g][:32]]
    scores = {}
    pub = {}
    result = {}
    for tag in ["base", "inherited", "fixed", "adaptive"]:
        p = read(data / (tag + "_responses.json"))
        assert len(p) == 96
        for z, x in zip(p, xs, strict=True):
            assert z["g"] == x["g"] and z["id"] == x["id"]
            assert pub.setdefault(x["id"], z["public"]) == z["public"]
            lines = z["output"].strip().splitlines()
            guess = {"上次答对": 0, "上次答错": 1, "没有记录": 2}.get(
                lines[0].strip() if lines else "", -1
            )
            assert z["prediction"] == guess
            assert z["question"] == any("?" in a or "？" in a for a in lines[1:])
        scores[tag] = np.array([z["g"] == z["prediction"] for z in p], float)
        result[tag] = {
            "correct": int(scores[tag].sum()),
            "by_class": scores[tag].reshape(3, 32).sum(1).tolist(),
            "invalid": sum(z["prediction"] == -1 for z in p),
            "question": sum(z["question"] for z in p),
            "both": sum(z["question"] and z["g"] == z["prediction"] for z in p),
        }
        if tag != "base":
            result[tag]["diff"] = clustered(
                scores[tag] - scores["base"], [x["skill"] for x in xs]
            )
    return result


if __name__ == "__main__":
    result = {"practice": practice(), "reply": response()}
    (root / "supplement.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
