"""Audit the actual swapped tokens and bootstrap the final paired first-token probe by item."""

import sys
import shutil
import numpy as np
from .run import ROOT, b


def audit():
    src = ROOT / "prior_probe01"
    a = b.load(src / "samples.json")
    by_id = {r["i"]: r for r in a}
    tok = b.load(src / "payload/cases.json")
    by_tok = {r["i"]: r["suffix"] for r in tok}
    tokenizer = b.Tokenizer.from_file(str(b.TOK))

    def parts(tokens):
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        head, sep, tail = text.rpartition(', "reason": ')
        assert sep and tail.endswith(', "diagnosis": "')
        return head, tail

    rows = list(b.rows(ROOT / "prior_read01/cases.jsonl"))
    trace = list(b.rows(src / "result/trace.jsonl"))
    assert len(by_id) == len(by_tok) == len(rows) == len(trace) == 140
    for r, p, v, t in zip(a, tok, rows, trace, strict=True):
        assert r["i"] == p["i"] == v["i"] == t["i"]
        assert r["q"] == by_id[r["peer"]]["q"] == v["q"]
        s = p["suffix"]
        assert (s["facts_only"] != s["wrong_facts"]) == r["swap_changed"]
        assert s["generated_reason"] == s["counterfactual"] == s["corrected"]
        head, _ = parts(s["facts_only"])
        assert head + ', "diagnosis": "' == tokenizer.decode(
            s["own"], skip_special_tokens=False
        )
        _, peer_reason = parts(by_tok[r["peer"]]["facts_only"])
        assert parts(s["wrong_facts"]) == (head, peer_reason)
        assert parts(s["generated_reason"]) == (head, '"", "diagnosis": "')
    _, group = np.unique([v["q"] for v in rows], return_inverse=True)
    k = int(group.max() + 1)
    draws = np.random.default_rng(42).integers(k, size=(10000, k))

    def interval(arr):
        return np.bincount(group, weights=arr, minlength=k)[draws].sum(1)

    totals = interval(np.ones(len(rows)))
    res = dict(
        n=len(rows),
        questions=k,
        swaps=sum(r["swap_changed"] for r in a),
        seed=42,
        draws=len(draws),
    )

    def correct(name):
        return np.array([int(v["answers"][name] == v["gold"]) for v in rows])

    for name in ("wrong_facts", "own", "generated_reason"):
        diff = correct("facts_only") - correct(name)
        res[name] = dict(
            fixes=int((diff > 0).sum()),
            breaks=int((diff < 0).sum()),
            delta=float(diff.mean()),
            ci95=np.quantile(interval(diff) / totals, [0.025, 0.975]).tolist(),
        )
    return res


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    ans = audit()
    b.save(out / "summary.json", ans)
    print(ans)
