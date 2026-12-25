"""Small deterministic tests. Script mode independently checks archived predictions."""
from pathlib import Path
import sys
import traceback
import unittest

import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.experiments.history_retrieval420.aligned_rank import (
    OUT, SOURCE, dump, expanded, fields, lines, rank_public, read, rows, sha, subset,
)


class TestAlignedRank(unittest.TestCase):
    def setUp(self):
        x = np.zeros((6, 35))
        x[:4, 3] = 1
        x[:2, 27] = 1
        x[4, 30] = 1
        x[[0, 1, 3], 4] = 1
        self.r = dict(x=x, pool=[dict(q=q, pos=i + 1) for i, q in enumerate("ABCBAE")])
        self.w = np.zeros(35)
        # Bias toward the most recent successful item within shared tags.
        self.model = dict(mode="relative", weights=np.eye(59)[36] + np.eye(59)[4])

    def test_relative_order(self):
        x = expanded(self.r["x"][:4])
        np.testing.assert_allclose(x[:, 35], [1/4, 1/3, 1/2, 1])
        np.testing.assert_allclose(x[:, 36], [1/3, 1/2, 1, 1])
        np.testing.assert_allclose(x[:, 38], [1/2, 1, 0, 0])

    def test_history_only(self):
        items = rank_public(self.r, self.w, self.model, 4)
        self.assertEqual([p["q"] for p in items], ["B", "A", "C"])
        self.assertEqual(items[0]["pos"], 4)
        self.assertEqual(rank_public({**self.r, "teacher": "E", "target": "E"},
                         self.w, self.model, 4), items)

    def test_fallback(self):
        self.r["x"][:, 3] = 0
        self.assertEqual([p["pos"] for p in rank_public(self.r, self.w, self.model, 1)], [5])
        self.assertEqual(rank_public(dict(x=np.empty((0,35)),pool=[]), self.w, self.model), [])


def verify(src, out):
    cfg = read(src / "config.json")
    assert all(sha(Path(k)) == v for k, v in cfg["inputs"].items())
    assert read(src / "selection.json")["chosen"] == "relative"
    data = joblib.load(SOURCE / "pool01/features.joblib")
    train = rows(src / "train_scored.jsonl")
    dev = rows(src / "dev_scored.jsonl")
    assert len(train) == 420 and len(dev) == 140
    dump(out / "config.json", dict(gpu=0, api=0, source=str(src), hashes={
        str(p): sha(p) for p in [Path(__file__), src / "config.json", src / "train_scored.jsonl",
            src / "dev_scored.jsonl", *sorted(src.glob("models*.json"))]}))
    ids = [t["id"] for t in train + dev]
    dump(out / "manifest.json", ids)
    results = []
    for fold in range(6):
        w = read(SOURCE / f"fit420/rank{fold}.json")["weights"]
        model = read(src / f"models{fold}.json")["relative"]
        weight = np.asarray(model["weights"])
        gradient = weight.copy()
        loss = weight @ weight / 2
        trained = 0
        for i, t in enumerate(train + dev):
            r = data[i]
            assert t["i"] == i and t["id"] == r["id"]
            if t["fold"] == fold:
                public = {"pool":r["pool"], "x":r["x"]}
                expected = t["relative"]
                assert rank_public(public, w, model) == expected["main"]
                assert rank_public(public, w, model, 10) == expected["order"]
                for p in expected["order"]:
                    h = fields(r["h"][p["pos"]-1])
                    assert h["qid"] == p["q"] != fields(r["now"])["qid"]
                    assert h["date"] <= fields(r["now"])["date"]
                continue
            if i >= 420 or not t["gold"]:
                continue
            z = subset(r, True)
            qs = [p["q"] for p in z["pool"]]
            g = set(t["gold"])
            assert g <= set(qs)
            y = np.asarray([1 / len(g) / qs.count(q) if q in g else 0. for q in qs])
            p = softmax(z["x"] @ weight)
            loss -= y @ np.log(p)
            gradient += z["x"].T @ (p - y)
            trained += 1
        assert trained == model["supervised"]
        assert abs(loss - model["loss"]) < 1e-8
        assert abs(np.linalg.norm(gradient) - model["final_grad"]) < 1e-8
        results.append(dict(fold=fold, supervised=trained, loss=float(loss),
                            grad=float(np.linalg.norm(gradient))))
    lines(out / "replay.jsonl", [dict(id=t["id"], selected=t["relative"]) for t in train + dev])
    return dict(ok=True, checks=560, cpu=True, models=results)


if __name__ == "__main__":
    src, out = (OUT / n for n in sys.argv[1:])
    out.mkdir(exist_ok=False)
    with (out / "run.log").open("x", encoding="utf8") as log, threadpool_limits(1):
        try:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAlignedRank)
            assert unittest.TextTestRunner(stream=log, verbosity=2).run(suite).wasSuccessful()
            dump(out / "status.json", verify(src, out))
        except BaseException:
            traceback.print_exc(file=log)
            dump(out / "status.json", dict(ok=False))
            raise
