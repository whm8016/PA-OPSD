"""Check actual LongTutor public token sequence, protocol, classification and generation, before grading."""

import sys, json, shutil
import numpy as np
from pathlib import Path
from .prepare import prior, rows, digest, write
from .task import read


def verify(root, stage, arm):
    folder = root / stage
    assert (folder / "exitcode").read_text().strip() == "0"
    d = folder / "result"
    files = d / arm / "responses.jsonl"
    meta = read(d / f"{arm}_deploy.json")
    baseline = prior / "neutral420"
    parent = baseline / "generate/responses.jsonl"
    assert digest(parent) == read(baseline / "verified.json")["sha256"]
    assert digest(files) == meta["file"]
    assert meta["batch"] == 4 and meta["limit"] == 192 and meta["greedy"]
    short = stage == "read01"
    n = 4 if short else 140
    assert meta["n"] == n
    formal = root / "cycle01/result"
    r = 1 if short else read(d / "receipt.json")["last"]
    name = f"r{r}_{arm}"
    training = read(formal / f"{name}_audit.json")
    assert (
        digest(formal / name / "adapter_model.safetensors")
        == meta["adapter"]
        == training["student"]
    )
    assert training["parent"] == read(formal / f"r{r}_decision.json")["parent_hash"]
    if not short:
        history = read(formal / "history.json")
        assert (
            history[-1]["inherited_hash"]
            == read(formal / f"r{r}_skill_audit.json")["student"]
        )
        assert read(root / "read01" / (arm + "_offline.json"))["n"] == 4
    labels = read(baseline / "audit.json")["diagnosis"]["labels"]
    refs = rows(prior.parent / "gold_evidence_first/inputs_v1/dev_references.jsonl")
    responses = rows(files)
    assert len(responses) == len({x["id"] for x in responses}) == n
    conf = np.zeros((4, 4), dtype=int)
    for y, z, u in zip(responses, rows(parent)[:n], refs[:n], strict=True):
        assert (y["id"], y["prediction"], y["prompt"]) == (
            z["id"],
            z["prediction"],
            z["prompt"],
        )
        assert y["id"] == u["sample_id"] and 0 < len(y["tokens"]) <= 192
        conf[labels.index(u["target"]["diagnosis"]), labels.index(y["prediction"])] += 1
    actual = conf.sum(1)
    diag = dict(
        n=n,
        labels=labels,
        confusion=conf.tolist(),
        correct=int(conf.trace()),
        support=actual.tolist(),
        recall=(conf.diagonal() / actual.clip(min=1)).tolist(),
        macro_f1=float(
            (2 * conf.diagonal() / (actual + conf.sum(0)).clip(min=1)).mean()
        )
        if min(actual) > 0
        else None,
    )
    print(arm, diag["n"], diag["correct"], diag["macro_f1"])
    write(folder / (arm + "_offline.json"), diag)
    if not short:
        assert (
            diag["confusion"] == read(baseline / "audit.json")["diagnosis"]["confusion"]
        )
        tag = "skill" if arm == "skill" else "sft_control"
        dst = root / tag / "generate"
        dst.mkdir(parents=True)
        shutil.copyfile(files, dst / "responses.jsonl")
        assert digest(dst / "responses.jsonl") == meta["file"]
        write(dst / "config.json", meta)
        write(
            root / tag / "verified.json",
            dict(
                name=tag,
                dev=n,
                sha256=meta["file"],
                train=name,
                diagnosis=diag,
                empty=sum(not y["content"].strip() for y in responses),
                cap=sum(len(y["tokens"]) == 192 for y in responses),
                adapter=meta["adapter"],
            ),
        )


if __name__ == "__main__":
    assert __debug__
    for a in sys.argv[3:]:
        verify(Path(sys.argv[1]), sys.argv[2], a)
