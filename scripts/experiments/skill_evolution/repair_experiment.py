"""Round-two intervention on BUPT. Run each phase in a fresh prepared directory."""

import sys
from pathlib import Path

import feedback
import run as r
from cases import rows
from learn import read, train
from program import execute

import external

PARENT = "1d047d2c9efb8cedd2fa1f26c9da4f87412db772f4a6e631c03ed99d65ee1c7d"
MODES = ["uniform", "repair", "sft", "uniformBalanced", "repairBalanced", "sftBalanced"]


def main(phase):
    if phase not in ["probe", "smoke", "train"] or Path("config.json").exists():
        raise ValueError("Choose probe, smoke or train in a fresh directory")
    parent = Path("parent/adapter_model.safetensors")
    assert r.sha(parent) == PARENT
    skill = read("skill.json")
    admission = read("admission.json")
    assert (
        skill["program"] == [True, "latest", 2]
        and admission["passed"]
        and admission["method"] == "compact"
    )
    skill["method"] = "compact"
    binding = {
        str(k): r.sha(k)
        for k in [
            *sorted(Path("data03").glob("*.json")),
            *sorted(Path(".").glob("*.py")),
            parent,
            Path("skill.json"),
            Path("admission.json"),
            Path("external01.json"),
        ]
    }
    last = {"smoke": "probe", "train": "smoke"}.get(phase)
    if last:
        receipt = read("previous.json")
        assert (
            receipt["phase"] == last
            and receipt["binding"] == binding
            and receipt["complete"]
        )
    r.init()
    assert r.abc == [32, 33, 34]
    r.restore(parent)
    train_rows = rows("learn2")
    control = rows("confirm2")
    people = external.load()
    seen = set()
    for pool in [train_rows, control, people, rows("source2"), rows("gate2")]:
        ids = {x["uid"] for x in pool}
        assert not ids & seen
        seen.update(ids)
    assert len(train_rows) == 288 and len(control) == 384
    assert all(execute(x, skill["program"])[0] == x["g"] for x in train_rows)
    smoke = phase != "train"
    if smoke:
        control = rows("source2")[:6]
        subset = [
            {**x, "skill": x["k"], "concepts": [z[1] for z in x["history"]]}
            for x in control[:3]
        ]
        assert sorted(x["g"] for x in subset) == [0, 1, 2]
    else:
        subset = [x for i in range(3) for x in [a for a in people if a["g"] == i][:32]]
    r.evaluate(control, "before")
    if phase == "probe":
        r.evaluate(train_rows[:6], "teacher", "compact", skill)
        feedback.evaluate(subset, "old")
        feedback.evaluate(subset, "exact", exact=True)
    else:
        shared = {}
        order = None
        receipt = {}
        for mode in MODES:
            path = train(parent, mode, 42, 2, skill, smoke=smoke)
            tag = mode + "42_r2"
            ts = read(tag + "_targets.json")
            st = read(tag + "_steps.json")
            assert (
                st["parent"] == PARENT
                and r.sha(path) == st["child"]
                and st["effective"] > 0
            )
            assert (
                st["reloaded"]
                and st["teacher_same"]
                and len(st["steps"]) == (1 if smoke else 48)
            )
            uids = [s["uid"] for s in st["steps"]]
            if order is None:
                order = uids
            assert order == uids
            for t in ts:
                assert shared.setdefault(t["id"], t["public"]) == t["public"]
                if not mode.startswith("sft"):
                    assert shared.setdefault(
                        "teacher_" + t["id"], [t["teacher"], t["priv"]]
                    ) == [t["teacher"], t["priv"]]
            r.evaluate(control, mode + "_after")
            if not smoke:
                external.evaluate(people, mode)
            feedback.evaluate(subset, mode + "_old")
            feedback.evaluate(subset, mode + "_exact", exact=True)
            stats = {}
            for name in ["old", "exact"]:
                pred = read(mode + "_" + name + "_responses.json")
                assert [x["id"] for x in pred] == [x["id"] for x in subset]
                assert all(
                    shared.setdefault(name + "_" + v["id"], v["public"]) == v["public"]
                    for v in pred
                )
                stats[name] = {
                    "n": len(pred),
                    "correct": sum(v["prediction"] == v["g"] for v in pred),
                    "invalid": sum(v["prediction"] == -1 for v in pred),
                    "missing": sum(v["prediction"] == v["g"] == 2 for v in pred),
                }
            receipt[mode] = stats
            r.save("feedback_scores", receipt)
    assert r.sha(parent) == PARENT
    r.save(
        "receipt",
        {
            "phase": phase,
            "binding": binding,
            "complete": True,
            "api": 0,
            "parent": PARENT,
        },
    )


if __name__ == "__main__":
    main(sys.argv[1])
