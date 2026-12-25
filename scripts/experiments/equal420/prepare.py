"""Materialize the original 3.191 bundle with a single KL weighting change."""
import difflib
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path("outputs/pa_opsd")
RUN = ROOT / "equal420_20261221_r1"
OLD = ROOT / "grounded_opd_bupt_20261215_r1"
BASELINES = ROOT / "privilege_missing_20261217_r1/final01/students.jsonl"
OLD_SFT = ROOT / "warm420_bupt_20261215_r1/sft420/generate/responses.jsonl"
OLD_JOINT = OLD / "uniform/generate/responses.jsonl"
DATA = OLD / "train.tgz"
BRIDGE = "scripts/experiments/study_cards/bridge_opd.py"
ENTRY = "scripts/experiments/study_cards/grounded_opd/run.py"
PARENT = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"
GPU = "GPU-760c40d5-8d01-5096-8dba-8e3e117f1550"
PORT = 21592


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def write(path, obj):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def encode_rows(path, records):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare():
    assert sha(DATA) == read(OLD / "bundle.json")["sha256"]
    historical = read(OLD / "uniform/config.json")
    sft, joint, baseline = [rows(p) for p in (OLD_SFT, OLD_JOINT, BASELINES)]
    assert len(sft) == len(joint) == len(baseline) == 140
    for a, b, record in zip(sft, joint, baseline, strict=True):
        assert all(a[k] == b[k] for k in ("id", "prediction", "prompt"))
        assert a["id"] == record["id"]
        for k, prediction in (("joint42", b), ("sft42", a)):
            assert prediction["id"] == record["id"]
            assert len(record["data"][k]["scores"]) == 6
    plan = dict(
        source_sha=sha(DATA), parent=PARENT, base=historical["base"],
        train_ids=historical["ids"], dev_ids=historical["dev"],
        baseline_sha={str(p):sha(p) for p in (OLD_SFT,OLD_JOINT,BASELINES)},
        seed=42, batch=4, training_steps=105, learning_rate=5e-5,
        ce=0.5, kl=0.5, kl_weight_per_position=1, temperature=0.8,
        top_p=0.95, generation_cap=192, development=140, api_cap=160,
        port=PORT, gpu=GPU,
    )
    assert len(set(plan["train_ids"])) == 420 and len(set(plan["dev_ids"])) == 140
    assert not set(plan["train_ids"]) & set(plan["dev_ids"])
    assert [x["id"] for x in baseline] == plan["dev_ids"]
    assert historical["parent"] == PARENT and historical["weights"] == [3, 1]
    assert historical["seed"] == 42 and historical["batch"] == 4
    record, diffs = {}, []
    with tarfile.open(DATA, "r:gz") as source, tarfile.open(RUN / "equal420.tgz", "x:gz") as target:
        for member in source.getmembers():
            assert member.isfile() and ".." not in Path(member.name).parts
            blob = source.extractfile(member).read()
            before = hashlib.sha256(blob).hexdigest()
            if member.name in (BRIDGE, ENTRY):
                before_text = blob.decode()
                if member.name == BRIDGE:
                    assert before == historical["code"]["bridge_opd.py"]
                    key, new = "    w[:8] = 3", "    w[:8] = 1"
                else:
                    assert before == historical["entry"]
                    key, new = "        weights=[3, 1],", "        weights=[1, 1],"
                assert before_text.count(key) == 1
                after = before_text.replace(key, new)
                compile(after,member.name,"exec")
                diffs.extend(difflib.unified_diff(before_text.splitlines(True),after.splitlines(True),fromfile=member.name,tofile=member.name))
                blob = after.encode()
            member.size = len(blob)
            target.addfile(member, io.BytesIO(blob))
            record[member.name] = hashlib.sha256(blob).hexdigest()
    from .verify import check_loss
    check_loss(RUN / "equal420.tgz")
    (RUN/"training.diff").write_text("".join(diffs),encoding="utf8")
    plan["package_sha"] = sha(RUN/"equal420.tgz")
    plan["file_sha"] = record
    write(RUN / "plan.json", plan)
    print("420 exact training IDs, 140 exact development IDs and both cached baselines verified")


if __name__ == "__main__":
    prepare()
