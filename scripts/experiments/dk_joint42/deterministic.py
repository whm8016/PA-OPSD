"""Run the pinned continuation unmodified and fingerprint all student tensors at step one."""

import hashlib
import json
import os
import runpy
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook


def require_determinism():
    assert (
        os.environ["PYTHONHASHSEED"] == "0"
        and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    )
    torch.use_deterministic_algorithms(True)
    assert (
        torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
    )


def fingerprint(params):
    h = hashlib.sha256()
    count = 0
    for p in params:
        assert p.requires_grad and torch.isfinite(p).all()
        x = p.detach().cpu().contiguous()
        h.update(str((x.dtype, tuple(x.shape))).encode())
        h.update(x.view(torch.uint8).numpy().tobytes())
        count += x.numel()
    return {"params": len(params), "numel": count, "weights_sha256": h.hexdigest()}


def main():
    require_determinism()
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    assert (
        cfg["deterministic"]
        and cfg["sha"]["deterministic.py"]
        == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    )
    steps = []

    def observe(opt, args, kwargs):
        assert torch.are_deterministic_algorithms_enabled() and isinstance(
            opt, torch.optim.AdamW
        )
        params = opt.param_groups[0]["params"]
        steps.append(len(steps) + 1)
        if len(steps) == 1:
            assert len(opt.param_groups) == 1 and all(
                opt.state[p]["step"].item() == 1 for p in params
            )
            record = fingerprint(params)
            assert record["params"] == 392 and record["numel"] == 20185088
            data = {
                **record,
                "deterministic": True,
                "seed": 42,
                "cublas": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            }
            with Path("result/step1.json").open("x") as f:
                json.dump(data, f)

    with register_optimizer_step_post_hook(observe):
        runpy.run_path("gpu.py", run_name="__main__")
    assert len(steps) == (1 if cfg["smoke"] else 32)
    assert torch.are_deterministic_algorithms_enabled()


if __name__ == "__main__":
    main()
