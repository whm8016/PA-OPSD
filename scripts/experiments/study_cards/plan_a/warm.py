"""Stage two: two independent copies of the matched SFT adapter on one fixed base."""
import math
import torch
from .prepare import check, data
from .. import content_opsd as op

PARENT = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"
CFG = "3a2ecd27bc4f58d4a9e71a4aaaae5e3542f91310bac7f773ac99136c5e9764f6"


def validate(path):
    check(data.digest(path / "adapter_model.safetensors") == PARENT, "wrong parent")
    check(data.digest(path / "adapter_config.json") == CFG, "wrong config")
    return PARENT


def weights(path):
    from safetensors.torch import load_file
    return load_file(str(path / "adapter_model.safetensors"))


def initialize(model, path):
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, weights(path), adapter_name="default")
    model.load_adapter(str(path), adapter_name="snapshot", is_trainable=False)
    model.set_adapter("default")


@torch.no_grad()
def reference(model, p, s):
    check(model.active_adapter == "default", "active student")
    try:
        model.set_adapter("snapshot")
        # PEFT can set the selected adapter trainable. Explicitly freeze it.
        model.requires_grad_(False)
        return op.logits(model, p, s)
    finally:
        model.set_adapter("default")


def change(a, b, a0, b0, scale):
    # Frobenius norm of scale * (BA - B0A0) without expanding the full matrices.
    x = torch.cat((a, a0), dim=0).double()
    y = torch.cat((b, -b0), dim=1).double()
    return abs(scale) * math.sqrt(max(0.0, ((y.T @ y) * (x @ x.T)).sum().item()))


@torch.no_grad()
def audit(model, path, initial):
    validate(path)
    src = weights(path)
    check(model.active_adapter == "default", "wrong active adapter")
    for n, p in model.named_parameters():
        student = ".default." in n and ".lora_" in n
        check(p.requires_grad == student, n)
        if not student:
            check(p.grad is None, "gradient leak " + n)
    norms = {}
    for name, m in model.named_modules():
        if not hasattr(m, "lora_A") or "default" not in m.lora_A:
            continue
        check(m.scaling["default"] == m.scaling["snapshot"] == 2, name)
        mats = []
        for key in ("lora_A", "lora_B"):
            pair = getattr(m, key)
            a, a0 = pair["default"].weight, pair["snapshot"].weight
            check(a.data_ptr() != a0.data_ptr(), "alias")
            check(torch.equal(a0.cpu(), src.pop(f"{name}.{key}.weight")), "snapshot changed")
            if initial:
                check(torch.equal(a, a0), "initial mismatch")
            mats.append((a.cpu(), a0.cpu()))
        if not initial:
            (a,a0),(b,b0) = mats
            d = change(a,b,a0,b0,m.scaling["default"])
            check(math.isfinite(d) and d > 0, "no stage-two movement")
            norms[name] = {"frobenius": d}
    check(not src and (initial or len(norms)==196), "adapter coverage")
    return norms
