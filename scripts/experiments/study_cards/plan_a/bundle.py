"""Create a local training bundle, using the old import closure and its base pin."""

import argparse
import io
import tarfile
from pathlib import Path

from .prepare import ORIGINAL, check, data
from .train import ARMS, load


def build(inputs, out):
    for arm in ARMS:
        load(inputs, arm)
    files = {}
    with tarfile.open(ORIGINAL / "inputs.tgz") as src:
        for item in src:
            if item.isfile() and (
                item.name.endswith(".py") or item.name == "pin/base_verification.json"
            ):
                name = Path(item.name)
                check(not name.is_absolute() and ".." not in name.parts, "bad path")
                payload = src.extractfile(item).read()
                if name.suffix == ".py":
                    check(
                        payload == name.read_bytes(), "changed dependency " + item.name
                    )
                files[item.name] = payload
    check("pin/base_verification.json" in files, "base verification missing")
    for path in Path(__file__).parent.glob("*.py"):
        if path.name not in {"audit.py", "bundle.py"}:
            files["scripts/experiments/study_cards/plan_a/" + path.name] = (
                path.read_bytes()
            )
    for name in (
        "manifest.json",
        "public128.jsonl",
        "dev.jsonl",
        "epi.jsonl",
        "sft.jsonl",
        "vanilla.jsonl",
        "grpo.jsonl",
        "epi420.jsonl",
    ):
        files["inputs/" + name] = (inputs / name).read_bytes()
    with tarfile.open(out, "x:gz") as dest:
        for name, payload in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            dest.addfile(info, io.BytesIO(payload))
    with tarfile.open(out) as archive:
        check(
            sorted(files) == sorted(archive.getnames())
            and all(archive.extractfile(k).read() == v for k, v in files.items()),
            "bundle mismatch",
        )
    data.write_json(
        out.with_suffix(".json"), {"sha256": data.digest(out), "members": sorted(files)}
    )
    print(out, len(files), data.digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    build(**vars(parser.parse_args()))
