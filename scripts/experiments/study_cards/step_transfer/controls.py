"""Test hand gates, fitting, cue selection and public counterfactuals independently."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..grounded_opd.align import fields
from ..lesson_rank.pack import ROOT
from .actions import ACTIONS, supported
from .metric import comparison, fit, load, norm, prepare, read, sha, task, write
from .policy import policy, qid


def cv_control(model):
    a = model["examples"]
    f = [prepare(x["record"]) for x in a]
    arr = np.array([[comparison(v, w) for w in f] for v in f], float)
    i, j = np.triu_indices(len(a), k=1)
    target = np.array(
        [
            float(a[x]["action"] is not None and a[x]["action"] == a[y]["action"])
            for x, y in zip(i, j, strict=True)
        ]
    )
    groups = np.array([norm(z["record"]) for z in a])
    rng = np.random.default_rng(42)
    opportunities = []
    for g in np.unique(groups):
        test = groups == g
        keep = ~(test[i] | test[j])
        x, y = arr[i[keep], j[keep]], target[keep]
        w, _ = fit(x, y)
        random_w, _ = fit(x, rng.permutation(y))
        library = [z for z, b in zip(a, test, strict=True) if not b]
        for u in np.where(test)[0]:
            v = arr[u, ~test]
            truth = a[u]["action"]
            q = a[u]["record"]

            def predict(weights, v=v, library=library):
                p = expit(v @ weights)
                return library[int(np.argmax(p))]["action"] if max(p) >= 0.5 else None

            learned = predict(w)
            shuffled = predict(random_w)
            candidates = [k for k in ACTIONS if supported(k, q)]
            rule = candidates[0] if len(candidates) == 1 else None
            opportunities.append(
                {
                    "qid": a[u]["qid"],
                    "truth": truth,
                    "unguarded": learned,
                    "guarded": learned if learned in candidates else None,
                    "rules": rule,
                    "shuffle": shuffled if shuffled in candidates else None,
                    "lex": library[int(np.argmax(v[:, 1]))]["action"],
                }
            )
    return opportunities


def run(root, out):
    assert __debug__
    out.mkdir()
    model = load(root / "fit02/model.json")
    assert sha(root / "fit02/model.json") == load(root / "write04/lock.json")["model"]
    cv = cv_control(model)
    results = {}
    for k in ["unguarded", "guarded", "rules", "shuffle", "lex"]:
        results[k] = {
            "n": len(cv),
            "accepted": sum(bool(v[k]) for v in cv),
            "hits": sum(bool(v[k]) and v[k] == v["truth"] for v in cv),
        }
    write(out / "cv.jsonl", cv)
    print(results, flush=True)
    rows = []
    alias = read(ROOT / "lesson_rank_20261216_r1/neighbor01/intervention.jsonl")
    for alt, r, v in zip(
        alias,
        read(root / "input02/public.jsonl"),
        read(root / "write04/responses.jsonl"),
        strict=True,
    ):
        assert alt["id"] == r["id"] == v["id"]
        pub, base = r["public"], r["base"]
        h, c, _ = task(pub)
        original = policy(pub, base, model)
        assert original == (v["content"], v["trace"])
        assert alt["original"] == qid(h)
        before = pub[1]["content"].replace(
            "[" + alt["original"] + "]", "[" + alt["replacement"] + "]", 1
        )
        assert before == alt["public"][1]["content"]
        result = policy(alt["public"], base, model)

        def variant(records, pub=pub):
            head, card, end = fields(pub[1]["content"])
            z = copy.deepcopy(pub)
            card["可引用历史"] = records
            z[1]["content"] = (
                head
                + "学情记录\n"
                + json.dumps(card, ensure_ascii=False)
                + "\n预测诊断："
                + end
            )
            return z

        swapped = policy(variant(list(reversed(c))), base, model)
        neutral = policy(pub, "", model)
        no_good = policy(
            variant([s for s in c if not s.endswith("结果: 正确")]), "", model
        )
        assert no_good[0] == "" and no_good[1]["reason"] != "transfer"
        changed = v["trace"]["reason"] == "transfer"
        candidates = [k for k in ACTIONS if supported(k, h)]
        rule = bool(
            len(candidates) == 1
            and norm(h) not in {norm(t["record"]) for t in model["examples"]}
            and any(
                qid(t) != qid(h)
                and t.endswith("结果: 正确")
                and supported(candidates[0], t)
                for t in c
            )
        )
        rows.append(
            {
                "id": r["id"],
                "changed": changed,
                "same_alias": original == result,
                "same_swap": original == swapped,
                "same_no_draft": original[0] == neutral[0] if changed else None,
                "rule": rule,
                "rule_same": rule and changed and candidates[0] == v["trace"]["action"],
            }
        )
    write(out / "public.jsonl", rows)
    results["deploy"] = {k: sum(bool(v[k]) for v in rows) for k in rows[0] if k != "id"}
    print(results["deploy"])
    (out / "summary.json").write_text(json.dumps(results, indent=2), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
