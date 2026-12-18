import sys
from pathlib import Path

from ..lesson_rank.pack import OLD
from .metric import extract, load, read, sha, write


def run(p, out):
    assert __debug__
    out.mkdir()
    a = OLD / "uniform/generate/responses.jsonl"
    data = load(p / "manifest.json")
    assert (
        sha(a) == data["sources"]["uniform"]["dev"]
        and sha(p / "public.jsonl") == data["dev"]
    )
    train = read(p / "train.jsonl")
    train_ids = {r["id"].split("||")[0] for r in train}
    qids = {extract(r["public"])[0] for r in train}
    inputs = []
    for r, v in zip(read(p / "public.jsonl"), read(a), strict=True):
        assert r["id"] == v["id"] and r["texts"][0] == v["content"]
        assert (
            r["id"].split("||")[0] not in train_ids
            and extract(r["public"])[0] not in qids
        )
        inputs.append({"id": r["id"], "public": r["public"], "base": v["content"]})
    assert len(inputs) == 140
    write(out / "public.jsonl", inputs)
    print(len(inputs), sha(out / "public.jsonl"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
