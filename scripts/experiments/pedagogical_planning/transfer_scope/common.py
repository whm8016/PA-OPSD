import json
import shutil
import sys
import traceback
from pathlib import Path

from ..event_readout.features import unpack
from ..event_readout.run import (
    LABELS,
    lines as lines,
    read,
    release,
    root,
    sha,
    source,
    truth,
    write,
)

old = root / "pedagogical_planning/event_readout_20261219_r1"
new = root / "transfer420_20261219_r1/build03/teacher_only"
struct = root / "structure420_20261219_r1/release/teacher_only"
emb = root / "harness_embedding_20261216_r1"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def go(fn):
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    for p in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(p, out / p.name)
    status = out / "status"
    status.write_text("running")
    try:
        write(
            out / "config.json",
            {
                "argv": sys.argv,
                "api": 0,
                "device": "cpu",
                "seed": 42,
                "labels": LABELS,
                "inputs": {
                    str(p): sha(p)
                    for p in [
                        old / "fit01/samples.jsonl",
                        old / "fit01/scores.npz",
                        new / "pairs.jsonl",
                        new / "train420.jsonl",
                        struct / "items.jsonl",
                        emb / "embedding.npy",
                        release / "items.jsonl",
                    ]
                },
            },
        )
        fn(out, *sys.argv[2:])
        status.write_text("complete")
    except Exception:
        status.write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


def inputs(size=700):
    meta = list(read(old / "fit01/samples.jsonl"))[:size]
    assert len({r["id"].split("||")[0] for r in meta}) == size
    lines_in = (
        row
        for name in ("sft_memory_first", "stage2", "dev_prompts")
        for row in source(name)
    )
    import itertools

    for j, (r, t) in enumerate(
        zip(meta, itertools.islice(lines_in, size), strict=True)
    ):
        assert r["id"] == t["sample_id"]
        h, c, qs = unpack(t["messages"][1]["content"])
        assert (
            r["qid"] == c["qid"]
            and r["qs"] == qs
            and sum(v["date"] < c["date"] for v in h) == r["n"]
        )
        yield r, h, c, truth(t) if j < 420 else None
