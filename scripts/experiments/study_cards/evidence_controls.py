"""Run pilot then 3 additional controls on fresh adapters. Reuse one verified file manifest."""

import argparse
import gc
import time
from pathlib import Path

import torch

from . import evidence_policy as e


def controls(model, out, replicate=False, mixed=False):
    pin = Path("pin")
    check = e.b.op.verified_base
    receipt = check(pin, model)

    def state():
        return [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(model.iterdir())
            if p.is_file()
        ]

    initial = state()

    def validated(path, requested):
        assert (
            path.resolve() == pin.resolve()
            and requested.resolve() == model.resolve()
            and state() == initial
        )
        return receipt

    e.b.op.verified_base = validated
    try:
        jobs = [
            ("check_hard", "online", "hard"),
            ("check_map", "online", "aligned"),
            ("hard", "online", "hard"),
            ("aligned", "online", "aligned"),
            ("aligned_fixed", "fixed", "aligned"),
        ]
        if replicate:
            comparison = (
                [("online", "online", "mixed"), ("fixed", "fixed", "mixed")]
                if mixed
                else jobs[-2:]
            )
            jobs = [
                (f"{name}_{seed}", method, feedback)
                for seed in (314, 2718)
                for name, method, feedback in comparison
            ]
        for name, method, feedback in jobs:
            if name == "hard":
                for _ in range(900):
                    if (out / "controls_ok").exists():
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError("Review missing")
            print(name, flush=True)
            e.root = out / name
            e.root.mkdir()
            pilot = name.startswith("check_")
            e.args = argparse.Namespace(
                model=model,
                method=method,
                feedback=feedback,
                seed=int(name.split("_")[-1]) if replicate else 42,
                smoke=pilot,
            )
            e.run()
            del e.model, e.tok
            gc.collect()
            torch.cuda.empty_cache()
            (out / (name + ".exit")).write_text("0")
    finally:
        e.b.op.verified_base = check


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--replicate", action="store_true")
    p.add_argument("--mixed", action="store_true")
    args = p.parse_args()
    controls(args.model, Path("."), args.replicate, args.mixed)
