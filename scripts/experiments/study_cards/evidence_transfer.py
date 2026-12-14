"""Hold the scenario misleadingly close while varying the math relation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from . import evidence_policy as e


def run(model, output):
    e.args = argparse.Namespace(smoke=False)
    output.mkdir()
    data = Path("crossed.tsv").read_bytes()
    rows = list(csv.DictReader(data.decode("utf8").splitlines(), delimiter="\t"))
    assert len(rows) == 20

    def stub(text):
        return "[0]\n填空: " + text + "\n知识点: omitted"

    tests = {
        f"{i}_{q}_{o}": (stub(r["q" + q]), stub(r["o" + o]))
        for i, r in enumerate(rows)
        for q in "ab"
        for o in "ab"
    }
    e.root = output
    base = e.b.op.verified_base(Path("pin"), model)
    e.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    e.alphabet = [e.tok.encode(j, add_special_tokens=False)[0] for j in "NY"]
    e.suffix = e.tok.encode(
        "\n复核：同意初判选Y，推翻初判选N。我的复核结果是：", add_special_tokens=False
    )
    e.model = e.b.op.baseline.new_student(model)
    e.model.eval()
    e.save(
        "config.json",
        {
            "data": hashlib.sha256(data).hexdigest(),
            "base": base["base_revision"],
            "controls": e.b.data.digest(Path(__file__)),
        },
    )
    e.eval_pairs(dict(list(tests.items())[:4]), "pilot")
    assert len(e.b.data.read_jsonl(output / "pilot.jsonl")) == 4
    e.eval_pairs(tests, "base")
    for name in ("online", "sft", "fixed", "hard", "aligned", "aligned_fixed"):
        root = Path("..") / name if name in ("online", "sft", "fixed") else Path(name)
        sha = e.b.data.digest(root / "adapter/adapter_model.safetensors")
        assert sha == json.loads((root / "receipt.json").read_text())["sha"]
        e.model.load_adapter(root / "adapter", adapter_name=name)
        e.model.set_adapter(name)
        e.model.eval()
        e.eval_pairs(tests, name)
        e.add("adapters.jsonl", {"model": name, "sha": sha})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    run(ap.parse_args().model, Path("transfer"))
