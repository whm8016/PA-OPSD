"""Ship only pinned dependencies, train panels and public dev prompts."""

import argparse
import tarfile
from pathlib import Path

from ..plan_a.train import MATCHED, check, data, load
from .prepare import PRIOR


def build(out):
    archive = PRIOR / "replay.tgz"
    check(
        data.digest(archive)
        == "86d45f6a8f2280246dc81328bfb4db34802b9dce4c1d81fcda8732ec723147ff",
        "original bundle",
    )
    d = out / "panel01/inputs"
    for arm in MATCHED:
        load(d, arm)
    package = out / "train.tgz"
    entry = "scripts/experiments/study_cards/plan_a/train.py"
    with tarfile.open(archive) as src, tarfile.open(package, "x:gz") as dst:
        for item in src:
            if item.name.startswith("inputs/"):
                continue
            if item.name == entry:
                dst.add(entry, arcname=entry)
            else:
                check(
                    item.name == "pin/base_verification.json"
                    or src.extractfile(item).read() == Path(item.name).read_bytes(),
                    item.name,
                )
                dst.addfile(item, src.extractfile(item))
        for name in ("manifest.json", "sft420.jsonl", "neutral420.jsonl", "dev.jsonl"):
            dst.add(d / name, arcname="inputs/" + name)
        dst.add(Path(__file__).with_name("run.sh"), arcname="run.sh")
    with tarfile.open(package) as src:
        check(src.extractfile(entry).read() == Path(entry).read_bytes(), "entry")
        data.write_json(
            out / "bundle.json",
            {
                "sha256": data.digest(package),
                "entry": data.digest(Path(entry)),
                "files": src.getnames(),
            },
        )
    print(package, data.digest(package))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
