"""Local offline BUPT payload preparation. No network or subprocesses."""

import json
import sys
import tarfile
from pathlib import Path

from aggregate import read, root
from prepare import digest


def prepare(out):
    import feedback
    import repair_experiment as experiment
    from cases import cases, chat
    from program import compact, execute
    from transformers import AutoTokenizer

    import external

    out.mkdir(exist_ok=False, parents=True)
    source = Path(__file__).parent
    code = [
        "cases",
        "learn",
        "run",
        "program",
        "feedback",
        "external",
        "verified_targets",
        "repair_experiment",
        "verify",
    ]
    payload = {x + ".py": source / (x + ".py") for x in code}
    payload.update(
        {"data03/" + p.name: p for p in sorted((root / "data03").glob("*.json"))}
    )
    payload.update(
        {
            "parent/adapter_model.safetensors": root
            / "round01/evolve42_r1/adapter_model.safetensors",
            "external01.json": root / "external01.json",
            "admission.json": root / "round02/admission.json",
            "skill.json": root / "round02/skill.json",
        }
    )
    assert digest(payload["parent/adapter_model.safetensors"]) == experiment.PARENT
    skill = read(payload["skill.json"])
    assert (
        skill["program"] == [True, "latest", 2]
        and read(payload["admission.json"])["method"] == "compact"
    )
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    )
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )

    def ids(msg):
        return tok.encode(
            tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )

    rows = [x for r in read(payload["data03/learn2.json"]) for x in cases(r)]
    q = read(root / "round02/uniform42_r2_targets.json")
    for x, t in zip(rows, q, strict=True):
        assert (
            x["id"] == t["id"] and execute(x, skill["program"])[0] == t["g"] == x["g"]
        )
        assert (
            ids(chat(x)) == t["public"]
            and ids(compact(x, "compact", skill)) == t["priv"]
        )
    assert q[2]["g"] == 2 and q[2]["target"][2] < max(q[2]["target"])
    xs = read(payload["external01.json"])
    for x, t in zip(xs, read(root / "locked01/evolve2_kc.json"), strict=True):
        assert x["id"] == t["id"] and ids(external.chat(x)) == t["tokens"]
    subset = [x for i in range(3) for x in [a for a in xs if a["g"] == i][:32]]
    inputs = []
    for x, r in zip(
        subset, read(root / "responses01/inherited_responses.json"), strict=True
    ):
        old, new = [ids(feedback.prompt(x, exact=v)) for v in (False, True)]
        assert old == r["public"] and x["id"] == r["id"]
        assert (
            old != new
            and len(new) + 64 <= 1024
            and ids(feedback.prompt(dict(x, g=77), exact=True)) == new
        )
        inputs.append({"id": x["id"], "public": old, "exact": new})
    (out / "feedback_inputs.json").write_text(json.dumps(inputs), encoding="utf8")
    file = out / "bundle.tar"
    with tarfile.open(file, "x") as tg:
        for name, f in payload.items():
            tg.add(f, arcname=name)
    config = {
        "state": "prepared only",
        "sha": digest(file),
        "files": {k: digest(v) for k, v in payload.items()},
        "n": len(rows),
        "kc": len(xs),
        "chinese": len(inputs),
        "max_chinese": max(len(x["exact"]) for x in inputs),
        "modes": experiment.MODES,
        "api": 0,
        "updates": 0,
    }
    (out / "manifest.json").write_text(json.dumps(config, indent=1), encoding="utf8")
    print(config["sha"], len(rows), len(xs), len(inputs), config["max_chinese"])


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
