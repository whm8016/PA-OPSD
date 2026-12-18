"""Offline source reconstruction, training audit and diagnosis. Never calls any model."""

import json, csv, sys, re
from pathlib import Path
from collections import Counter
import numpy as np
from . import task as t
from .prepare import digest, gold, src, prior, bank, rows, norm, write, leaves


def source_check(root):
    p = root / "panel01"
    t.load(p)
    m = t.read(p / "manifest.json")
    rebuilt = t.read(root / "panel02" / "manifest.json")
    assert m["files"] == rebuilt["files"]
    for k, v in rebuilt["files"].items():
        assert digest(root / "panel02" / k) == v
    for k, v in m["source"].items():
        if Path(k).name == "prepare.py":
            assert digest(Path(k)) == rebuilt["source"][k]
        else:
            assert digest(Path(k)) == v
    for k, v in m["files"].items():
        assert digest(p / k) == v
    blocked = {i.split("||")[0] for xs in t.read(gold)["ids"].values() for i in xs}
    q = t.read(bank)
    users = {}
    used = set()
    names = {}
    keys = set()
    for k, item in t.bank.items():
        assert item["stem"] == q[k]["content"] and item["kc"] == leaves(k)
    for name in m["counts"]:
        data = t.read(p / (name + ".json"))
        stems = set()
        ids = set()
        for x in data:
            uid = x["uid"]
            assert uid not in blocked and uid not in users
            users[uid] = set([(x["t"], x["k"], 0)] + [(s, j, y) for j, y, s in x["h"]])
            assert len(users[uid]) == 4 and all(s < x["t"] for j, y, s in x["h"])
            ids.update(j for s, j, y in users[uid])
            assert len(t.truth(x)) == 1
            assert len({norm(q[j]["content"]) for s, j, y in users[uid]}) == 4
        stems = {norm(q[k]["content"]) for k in ids}
        assert not stems & used and not ids & keys
        used.update(stems)
        keys.update(ids)
        names[name] = [len(data), len(ids), len(stems)]
    for row in csv.DictReader(src.open(encoding="utf8", newline="")):
        if row["uid"] not in users:
            continue
        for k, y, s, mask in zip(
            *(
                row[n].split(",")
                for n in ["questions", "responses", "timestamps", "selectmasks"]
            ),
            strict=True,
        ):
            if mask == "1":
                users[row["uid"]].discard((int(s), k, int(y)))
    assert all(not v for v in users.values())
    for f in ("neutral420", "dev"):
        for a in rows(prior / f"panel01/inputs/{f}.jsonl"):
            assert not set(re.findall(r"\[(\d+)\]", a["public"][1]["content"])) & keys
    dev = t.read(p / "dev.json")
    assert len(dev) == 140 and all(s < x["t"] for x in dev for j, y, s in x["h"])
    report = dict(
        groups=names,
        verified_records=len(users) * 4,
        excluded_students=len(blocked),
        ids=len(keys),
        stems=len(used),
        users=len(users),
        dev=len(dev),
        dev_eligible=sum(bool(t.truth(x)) for x in dev),
    )
    write(root / "data_audit.json", report)
    print(report)


def check_stage(root, stage):
    from safetensors.numpy import load_file

    d = root / stage
    assert (d / "exitcode").read_text().strip() == "0"
    f = d / "result"
    result = {}
    start = prior / "neutral420/adapter"
    parent = start
    for i in [0] if stage.startswith("smoke") else [1, 2, 3]:
        prefix = f"r{i}_" if i else ""
        if i:
            decision = t.read(f / (prefix + "decision.json"))
            assert decision["parent_hash"] == digest(
                parent / "adapter_model.safetensors"
            )
            if not decision["admission"]["accepted"]:
                continue
        old = load_file(str(parent / "adapter_model.safetensors"))
        comparison = None
        for arm in ["skill", "sft", "plain"]:
            name = prefix + arm
            r = t.read(f / (name + "_audit.json"))
            a = t.read(f / (name + "_roll.json"))
            w = f / name / "adapter_model.safetensors"
            assert (
                r["teacher_equal"]
                and r["reload"]
                and len(r["diff"]) == 196
                and min(r["diff"]) > 0
            )
            assert (
                digest(w) == r["student"]
                and digest(parent / "adapter_model.safetensors") == r["parent"]
            )
            assert max(r["grad"]) > 0 and len(r["grad"]) == len(a[0]["tokens"])
            assert len(a) == len(r["steps"]) * 4 == (96 if i else 4)
            assert all(z["lr"] == 5e-5 and z["norm"] > 0 for z in r["steps"])
            assert all(
                (x["teacher"] is None) == (arm == "sft")
                and x["p"] != x["teacher"]
                and len(x["tokens"]) > 0
                for x in a
            )
            common = [(x["uid"], x["view"], x["p"]) for x in a]
            if comparison is None:
                comparison = common
            assert comparison == common
            if i:
                assert {x["uid"] for x in a} == {
                    x["uid"] for x in t.read(root / f"panel01/learn{i}.json")
                }
                assert len(set((x["uid"], x["view"]) for x in a)) == 96
            new = load_file(str(w))
            assert new.keys() == old.keys() and len(new) == 392
            delta = [np.linalg.norm((new[k] - old[k]).astype(np.float64)) for k in old]
            assert min(delta) > 0
            result[name] = dict(
                parent=r["parent"],
                student=r["student"],
                delta=float(np.linalg.norm(delta)),
                effective_l2=float(np.linalg.norm(r["diff"])),
                steps=len(r["steps"]),
                tokens=r["tokens"],
                min_grad=min(z["norm"] for z in r["steps"]),
                direct=max(r["grad"]),
                tensors=len(delta),
            )
        if i and decision["skill"]["accepted"]:
            parent = f / (prefix + "skill")
        if i:
            assert decision["inherited_hash"] == digest(
                parent / "adapter_model.safetensors"
            )
    write(d / "local_check.json", result)
    print(stage, {k: [v["steps"], round(v["delta"], 4)] for k, v in result.items()})


if __name__ == "__main__":
    assert __debug__
    root = Path(sys.argv[1])
    for s in sys.argv[2:]:
        if s == "data":
            source_check(root)
        else:
            check_stage(root, s)
