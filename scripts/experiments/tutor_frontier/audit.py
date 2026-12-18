"""Independent CPU replay of all logged gradients, parent links, gate decisions and saved parameter changes."""

from pathlib import Path
import sys
from collections import Counter
from safetensors.numpy import load_file
import numpy as np
from .prepare import sha, read, save, stem
from .task import OPS, calc, contrast


def panel(p):
    base = p / "data01"
    data = read(base / "data.json")
    packet = base / "packet"
    for f, h in data["inputs"].items():
        assert sha(Path(f)) == h
    for k, h in read(packet / "manifest.json")["files"].items():
        assert sha(packet / k) == h
    groups = set()
    tr = set()
    for f in packet.glob("*.json"):
        if f.stem.startswith(("round", "gate", "probe")):
            for x in read(f):
                assert stem(x["q"]) not in tr
                tr.add(stem(x["q"]))
                for alt in x["alts"]:
                    a = contrast(x, alt)
                    assert [calc(y["a"], y["sym"], y["b"]) == y["rhs"] for y in a] == [
                        True,
                        False,
                        True,
                        False,
                    ]
                    assert a[0]["rhs"] == a[3]["rhs"] and a[1]["rhs"] == a[2]["rhs"]
    for k, xs in read(base / "keys.json").items():
        disk = read(packet / (k + ".json"))
        assert sha(packet / (k + ".json")) == sha(p / "eval01" / (k + ".json"))
        m = {x["id"]: x for x in disk}
        assert len(m) == len(disk) == len(xs) * 4
        for x in xs:
            assert stem(x["q"]) not in tr
            for i, y in zip(x["ids"], contrast(x, x["wrong"]), strict=True):
                assert dict(id=i, **y) == m.pop(i) and i not in groups
                groups.add(i)
        assert not m
    step = read(p / "eval01/step.json")
    assert not set(stem(x["q"]) for x in step) & tr
    assert len({x["id"] for x in step}) == 905 and all(
        set(x) == {"id", "q", "step"} for x in step
    )
    return dict(used=len(tr), ids=len(groups), step=len(step))


def gate(z):
    scores = np.asarray([x["logit"] for x in z]).reshape(-1, 4) > 0
    good = scores == [True, True, False, False]
    return dict(
        all=int(good.all(1).sum()),
        fields=good.sum(0).tolist(),
        n=len(good),
        flip=int((good[:, ::2] != good[:, 1::2]).sum()),
    )


def inspect(root, stage):
    d = root / stage
    assert (d / "exitcode").read_text().strip() == "0"
    p = d / "result"
    start = (
        root.parent
        / "tutor_loop_20261215_r1/cycle01/result/r1_skill/adapter_model.safetensors"
    )
    weights = {sha(start): start}
    if stage.startswith("open"):
        additional = [root / stage.replace("open", "cycle") / "result"]
    else:
        additional = []
    for folder in [p, *additional]:
        for f in folder.glob("*/adapter_model.safetensors"):
            weights[sha(f)] = f
    assert read(p / "binding.json")["parent"] == sha(start)
    runs = {}
    for f in sorted(p.glob("*_update.json")):
        tag = f.name.split("_update")[0]
        a = read(f)
        rows = read(p / (tag + "_tokens.json"))
        assert (
            a["reference_equal"]
            and a["reloaded"]
            and len(a["delta"]) == 196
            and min(a["delta"]) > 0
        )
        assert (
            sha(p / tag / "adapter_model.safetensors") == a["student"]
            and a["parent"] != a["student"]
        )
        before = load_file(str(weights[a["parent"]]))
        after = load_file(str(weights[a["student"]]))
        assert len(after) == 392 and after.keys() == before.keys()
        delta = [
            np.linalg.norm((after[k] - v).astype("float64")) for k, v in before.items()
        ]
        assert min(delta) > 0
        n = len(a["steps"])
        assert len(rows) == n * 16 and n == (1 if tag == "one" else 24)
        for j, z in enumerate(a["steps"]):
            s = np.asarray([row["target"] for row in rows[j * 16 : j * 16 + 16]])
            assert np.array_equal(s, [1, 1, -1, -1] * 4)
            logits = np.array(z["before"])
            loss = np.logaddexp(0, -s * logits).mean()
            grad = -s / (1 + np.exp(s * logits)) / 16
            assert (
                abs(loss - z["loss"]) < 1.0e-5 and max(abs(grad - z["grad"])) < 1.0e-6
            )
            assert z["lr"] == 2.0e-5 and z["norm"] > 0 and z["step"] == j + 1
        runs[tag] = dict(
            steps=n,
            norm_min=min(x["norm"] for x in a["steps"]),
            norm_max=max(x["norm"] for x in a["steps"]),
            delta_l2=float(np.linalg.norm(delta)),
            effective_l2=float(np.linalg.norm(a["delta"])),
            parent=a["parent"],
            student=a["student"],
        )
    if stage.startswith("cycle"):
        history = read(p / "history.json")
        prev = {a: sha(start) for a in ("adaptive", "uniform", "frozen")}
        for i, decisions in enumerate(history, 1):
            bank = read(p / f"g{i}_bank.json")
            group = read(root / f"data01/packet/round{i}.json")
            for arm, r in decisions.items():
                tag = Path(r["candidate"]).name
                assert runs[tag]["parent"] == prev[arm]
                before, after = [
                    read(p / (tag + suffix + ".json"))
                    for suffix in ["_before", "_after"]
                ]
                assert [x["tokens"] for x in before] == [x["tokens"] for x in after]
                b, c = gate(before), gate(after)
                assert b == r["before"] and c == r["after"]
                keep = (
                    c["all"] >= b["all"]
                    and c["fields"][0] >= b["fields"][0] - 2
                    and c["fields"][2] >= b["fields"][2] - 2
                )
                assert keep == r["keep"]
                if keep:
                    prev[arm] = runs[tag]["student"]
                assert r["sha"] == prev[arm]
                idx = bank[arm]["indices"]
                assert len(set(idx)) == 96 and Counter(
                    group[k]["op"] for k in idx
                ) == Counter({o: 24 for o in OPS})
                pool = read(p / f"g{i}_fixed_pool.json")
                assert [z["tokens"] for z in read(p / (tag + "_tokens.json"))] == [
                    pool[k * 4 + j]["tokens"] for k in idx for j in range(4)
                ]
    if stage.startswith("open"):
        rec = read(p / "receipt.json")
        for arm, m in rec["models"].items():
            prev = sha(start)
            for j in [1, 2, 3]:
                v = rec["events"][f"g{j}_{arm}"]
                folder = additional[0] if v["reused"] else p
                tag = Path(v["path"]).name
                log = read(folder / (tag + "_update.json"))
                assert log["parent"] == prev
                prev = log["student"]
            assert m["sha"] == prev
    print(stage, len(runs), sum(v["steps"] for v in runs.values()))
    save(d / "audit.json", dict(runs=runs, initial=sha(start)))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for stage in sys.argv[2:]:
        if stage == "panel":
            save(root / "panel_check.json", panel(root))
        else:
            inspect(root, stage)
