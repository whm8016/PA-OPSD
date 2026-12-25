"""Verify the full base snapshot before running the pinned inference-only worker."""

import hashlib
import json
import runpy
import sys
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    if not __debug__ or len(sys.argv) != 3:
        raise RuntimeError("usage: python contrast_worker.py BASE PARENT")
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    for name, expected in cfg["sha"].items():
        if digest(Path(name)) != expected:
            raise ValueError(name)
    pin = json.loads(Path("base_verification.json").read_text("utf8"))
    for name, expected in pin["verified"].items():
        if digest(Path(sys.argv[1]) / name) != expected:
            raise ValueError("wrong base: " + name)
    runpy.run_path("gpu.py", run_name="__main__")
    proof = {"base": pin["base_revision"], "bind": digest(Path("bind.json"))}
    Path("result/verified_base.json").write_text(json.dumps(proof), "utf8")


if __name__ == "__main__":
    main()
