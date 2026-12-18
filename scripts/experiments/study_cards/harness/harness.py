"""Inference from official public messages, with traceable history and optional Memory fallback."""

import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

from ..public_router import PublicRouter
from .experiment import data, packet, root
from .features import features, fields
from .memory import revise
from .paired_fit import design, readout
from .swap import robust

classifier = root / "harness_paired_20261216_r1"
ranker = root / "harness_choice_20261216_r1"


def combine(a, names=("bm25", "stable", "joint")):
    selected = []
    for name in names:
        for i in a[name]:
            if i not in selected:
                selected.append(i)
                break
    for i in a["joint"]:
        if len(selected) == 3:
            break
        if i not in selected:
            selected.append(i)
    return selected


def read_models(models, r, public):
    text, h, c, t, e = design(r, public)
    tok, scale = models["transform"]
    a, b, f, d = [s.transform([v]) for s, v in zip(scale, (h, c, t, e), strict=True)]
    basic = hstack([tok.transform([text]), a, b * 0.3], format="csr")
    aug = hstack([basic, 0.2 * f, 0.15 * d], format="csr")
    return {
        k: str(
            readout(
                models["tree"], np.array([c]), m.predict(basic if k == "base0" else aug)
            )[0]
        )
        for k, m in models["models"].items()
    }


def screen(row, positions):
    """Require tag support or text overlap; don't build a success story from ambiguous attempts."""
    index = {item["pos"]: item for item in row["pool"]}
    kept = []
    for pos in positions:
        item = index[pos]
        if item["unique"] and (item["x"][3] or item["x"][1] >= 0.1):
            kept.append(pos)
    return kept


class Harness:
    def __init__(self):
        hashes = data.read_json(root / "harness_verify_20261216_r1/config.json")[
            "artifacts"
        ]
        for p in [ranker / "ranker.json", classifier / "model420.joblib"]:
            if data.digest(p) != hashes[p.name]:
                raise ValueError("Harness artifact mismatch")
        self.old = PublicRouter()
        self.rank = {
            k: v
            for k, v in data.read_json(ranker / "ranker.json").items()
            if k in ("content", "reason")
        }
        self.model = joblib.load(classifier / "model420.joblib")
        self.name = data.read_json(classifier / "selection420.json")["best"]

    def predict(self, prompt, prior=None, *, raw=False):
        public = {"sample_id": prompt["sample_id"], "messages": prompt["messages"][:2]}
        cur, h = packet.tb.cc.unpack(public)
        r = features(public, self.old)
        ranks = robust(r, self.rank)
        indices = combine(ranks)
        pred = read_models(self.model, r, public)[self.name]
        full_pred = pred
        strict_pred = None
        if not raw:
            indices = screen(r, indices)
            if r["ties"]:
                # Recompute the candidate without same-clock observations. Do not
                # change the official-prefix fallback on an unstable disagreement.
                prev = [s for s in h if fields(s)["date"] < fields(cur)["date"]]
                msg = public["messages"][1]
                prefix, tail = msg["content"].split("\n\n### CURRENT QUESTION\n")
                if prefix.removeprefix("### INTERACTION HISTORY\n") != "\n\n".join(h):
                    raise ValueError("Unexpected public prefix")
                trimmed = dict(
                    msg,
                    content="### INTERACTION HISTORY\n"
                    + "\n\n".join(prev)
                    + "\n\n### CURRENT QUESTION\n"
                    + tail,
                )
                case = dict(public, messages=[public["messages"][0], trimmed])
                strict_pred = read_models(self.model, features(case, self.old), case)[
                    self.name
                ]
                if pred != strict_pred:
                    pred = r["prefix"]
            else:
                strict_pred = pred
        _, card, _ = packet.tb.cc.features(cur, h, (np.empty(0), np.empty(0)))
        card["可引用历史"] = [h[j - 1] for j in indices]
        response = {
            "id": r["id"],
            "prediction": pred,
            "baseline": r["prefix"],
            "positions": indices,
            "prefix_candidate": full_pred,
            "strict_candidate": strict_pred,
            "public": packet.messages(cur, {"prediction": pred, "card": card}),
        }
        if prior is not None:
            if prior.get("_key") != r["id"] or [
                m.get("id") for m in prior.get("memory", [])
            ] != ["Q1", "Q2", "Q3"]:
                raise ValueError("Missing or mismatched fallback")
            answers, trace = revise(
                r["queries"], cur, h, [m["answer"] for m in prior["memory"]]
            )
            response["memory"] = [
                {"id": f"Q{i}", "answer": s} for i, s in enumerate(answers, 1)
            ]
            response["memory_trace"] = trace
        else:
            _, trace = revise(r["queries"], cur, h, ["", "", ""])
            response["memory_trace"] = trace
            response["unresolved_queries"] = [
                f"Q{i + 1}" for i in range(3) if not any(m["k"] == i for m in trace)
            ]
        return response


if __name__ == "__main__":
    import argparse

    from threadpoolctl import threadpool_limits

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--fallback", type=Path)
    a = ap.parse_args()
    old = data.read_jsonl(a.fallback) if a.fallback else []
    cache = {r["_key"]: r for r in old}
    if len(cache) != len(old):
        raise ValueError("Duplicate fallback")
    with threadpool_limits(1), a.output.open("x", encoding="utf8") as f:
        engine = Harness()
        for row in data.read_jsonl(a.input):
            reply = engine.predict(row, cache[row["sample_id"]] if a.fallback else None)
            f.write(json.dumps(reply, ensure_ascii=False) + "\n")
