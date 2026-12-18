"""Build the frozen writer panel. No targets, references or prior replies in model messages."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

from ...diagnoser_evidence.evidence import fields
from ..classifier_content import unpack
from ..content_opsd import messages


def read(p):
    return [json.loads(l) for l in p.open(encoding="utf8")]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, obj):
    with p.open("x", encoding="utf8") as f:
        for row in obj:
            print(json.dumps(row, ensure_ascii=False), file=f)


def card(x):
    return json.loads(
        x["public"][1]["content"].split("\n学情记录\n")[1].split("\n预测诊断：")[0]
    )


def cross(old, new, raw):
    cur, hist = unpack(raw)
    now = fields(cur)
    assert (
        raw["sample_id"] == old["id"] == new["id"]
        and new["baseline"] == old["prediction"]
    )
    a, b = card(old), card(new)
    key = "可引用历史"
    assert {**a, key: []} == {**b, key: []} and len(hist) == 199
    assert [hist[i - 1] for i in new["positions"]] == b[key]
    for row in a[key] + b[key]:
        assert row in hist and fields(row)["date"] < now["date"]
    out = {}
    for arm, c, d in [
        ("A", a, old),
        ("B", b, old),
        ("C", a, new),
        ("D", b, new),
        ("R", {**b, key: b[key][::-1]}, old),
    ]:
        label = d["prediction"]
        out[arm] = {
            "id": old["id"],
            "prediction": label,
            "public": messages(cur, {"card": c, "prediction": label}),
        }
    assert out["A"] == old and out["D"]["public"] == new["public"]
    return out


def build(out):
    assert __debug__
    root = out.parent
    prior = root / "grounded_opd_bupt_20261215_r1"
    src = [
        prior / "panel01/inputs/dev.jsonl",
        root / "harness_cli_20261216_r1/out.jsonl",
        root / "gold_evidence_first/inputs_v1/dev_prompts.jsonl",
    ]
    base = prior / "uniform"
    cache = base / "generate/responses.jsonl"
    adapter = base / "adapter/adapter_model.safetensors"
    meta = json.loads((base / "verified.json").read_text("utf8"))
    assert (
        sha(src[0])
        == "49f71a9be049c7c2ca789c0c3ddc17c47199ab50cdf0a9bcfebd760c7c42b76d"
    )
    assert (
        sha(adapter)
        == meta["adapter"]
        == "d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0"
    )
    assert (
        sha(cache)
        == meta["sha256"]
        == "6f7795fbe33da2164cff3691dc3f8f7199da0bed238d4fc59e1ec546ab6b44fd"
    )
    panel = [cross(*rows) for rows in zip(*map(read, src), strict=True)]
    ids = [x["A"]["id"] for x in panel]
    assert len(set(ids)) == len(ids) == 140 and ids == [x["id"] for x in read(cache)]
    train = read(prior / "panel01/inputs/sft420.jsonl")
    for key in [
        lambda x: x["id"].split("||")[0],
        lambda x: x["public"][1]["content"].splitlines()[1],
    ]:
        assert not set(map(key, train)) & {key(x["A"]) for x in panel}
    jobs = []
    for i, x in enumerate(panel):
        for arm, row in x.items():
            alias = next(k for k, v in x.items() if v == row)
            jobs.append(dict(i=i, arm=arm, source=alias, **row))
    counts = {k: sum(j["source"] == j["arm"] == k for j in jobs) for k in panel[0]}
    print(counts)
    assert [counts[k] for k in "ABCD"] == [140, 137, 2, 2]
    pkg = prior / "train.tgz"
    assert (
        sha(pkg) == "7602c7661b3a20203c8cd5f16820de2704da6177a8e11882e5c4db18b5f400f3"
    )
    dump(out / "panel.jsonl", jobs)
    files = [
        *src,
        cache,
        adapter,
        pkg,
        out / "预案.md",
        out / "panel.jsonl",
        Path(__file__),
        Path(__file__).with_name("write_cross.py"),
    ]
    config = {
        "ids": ids,
        "unique": counts,
        "sha256": {str(f): sha(f) for f in files},
        "adapter": sha(adapter),
        "cache": sha(cache),
        "panel": sha(out / "panel.jsonl"),
    }
    (out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), "utf8"
    )
    with tarfile.open(pkg) as old, tarfile.open(out / "job.tgz", "x:gz") as new:
        for f in old:
            if f.name.startswith(("inputs/", "run.sh")):
                continue
            new.addfile(f, old.extractfile(f))
        for f in ["panel.jsonl", "config.json"]:
            new.add(out / f, arcname=f)
        new.add(files[-1], arcname="write_cross.py")
    print(sha(out / "job.tgz"))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
