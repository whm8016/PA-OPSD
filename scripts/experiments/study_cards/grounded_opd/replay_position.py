"""Offline position sensitivity on the archived student logits gradient norms."""
import math
import statistics
import sys
import tarfile
from pathlib import Path

from ...tutor_repair.task import add, digest, rows, write


def replay(example):
    recorded = example["kl_gradient"]
    length = len(example["tokens"])
    assert len(recorded) == length and 0 < length <= 192
    assert math.isclose(example["weight"], 0.5, abs_tol=5e-8)
    assert all(math.isfinite(value) and value >= 0 for value in recorded)
    assert sum(recorded) > 0
    old = [3 if i < 8 else 1 for i in range(length)]
    # PW-OPSD, sec. 3.4, eq. 5. Apply only the position schedule, keeping
    # the archived forward KL. Clipped per-vocabulary KL needs teacher logits.
    position = [
        0.25 + 0.75 / (1 + math.exp((0.30 - (i + 0.5) / length) / 0.10))
        for i in range(length)
    ]
    uniform = [
        norm * sum(old) / (weight * length)
        for norm, weight in zip(recorded, old, strict=True)
    ]
    weighted = [v * w for v, w in zip(uniform, position, strict=True)]
    assert all(
        math.isclose(v * w * length / sum(old), g, rel_tol=1e-12)
        for v, w, g in zip(uniform, old, recorded, strict=True)
    )
    return {
        "id": example["id"],
        "length": length,
        "old_first8": sum(recorded[:8]) / sum(recorded),
        "uniform_first8": sum(uniform[:8]) / sum(uniform),
        "weighted_first8": sum(weighted[:8]) / sum(weighted),
        "mean_weight": statistics.mean(position),
        "norm_ratio_to_uniform": sum(weighted) / sum(uniform),
    }


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    root = Path("outputs/pa_opsd/grounded_opd_bupt_20261215_r1")
    archive = root / "train.tgz"
    source = root / "uniform/rollouts.jsonl"
    assert digest(source) == "d9464115bfdaf69a6465572683a9e4b6ddc8cb021de3328491485868f388ae49"
    with tarfile.open(archive) as bundle:
        bridge = bundle.extractfile("scripts/experiments/study_cards/bridge_opd.py").read()
        assert b"w[:8] = 3" in bridge and b"(w * loss).sum() / w.sum()" in bridge
    entries = [replay(row) for row in rows(source)]
    assert len(entries) == len({row["id"] for row in entries}) == 420
    for entry in entries:
        add(out / "paired.jsonl", entry)
    means = {k: statistics.mean(r[k] for r in entries) for k in entries[0] if k != "id"}
    write(out / "done.json", dict(n=len(entries), api=0, updates=0, seed=42,
          code=digest(__file__), source=digest(source), archive=digest(archive),
          paired=digest(out / "paired.jsonl"), means=means))
    print(means)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
