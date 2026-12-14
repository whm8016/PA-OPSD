"""Optional, training-only supervision for historical records in an OPSD rollout."""

import hashlib
import json

from scripts.experiments.longtutor_reeval import run as archive


TARGET_SHA = "8d772a7811d9f1650c19be1cf3effaa3266e88361b8d59b90d477134fa1043cf"
WEIGHT = 0.1
TEMPERATURE = 0.1


def attach(records, path):
    if archive.digest(path) != TARGET_SHA:
        raise ValueError("Unverified training citation targets")
    targets = archive.index(archive.rows(path), "id")
    if len(targets) != 420:
        raise ValueError("Expected the training-only 420-case citation map")
    for record in records:
        target = targets[record["id"]]
        prompt = record["prompt_ids"]
        digest = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode("ascii")).hexdigest()
        if target["public_sha256"] != digest:
            raise ValueError("Token indices belong to a different public prompt")
        keys, positive = target["end_tokens"], target["positive"]
        if (not keys or keys != sorted(set(keys)) or not 0 <= keys[0] <= keys[-1] < len(prompt)
                or positive != sorted(set(positive)) or any(i < 0 or i >= len(keys) for i in positive)):
            raise ValueError("Invalid public evidence indices")
        record["evidence"] = target
    return {"targets": TARGET_SHA, "weight": WEIGHT, "temperature": TEMPERATURE}


def student_forward(model, public, response, first, last, evidence, forward):
    """Compute the ordinary decision logits and an optional pointer loss in one forward."""
    from torch.nn import functional as F

    if evidence is None or not evidence["positive"]:
        return forward(model, public, response, first, last), None
    # The response is generated anew by the current adapter. Its diagnosis span is
    # relative to the response, whereas the record ends are absolute prompt indices.
    query = len(public) + first - 1
    positions = [query, *evidence["end_tokens"]]
    states = []

    def gather(_module, _inputs, output):
        states.append(output[0, positions, :])

    hook = model.get_base_model().model.norm.register_forward_hook(gather)
    try:
        logits = forward(model, public, response, first, last)
    finally:
        hook.remove()
    if len(states) != 1:
        raise RuntimeError("Expected one final decoder normalization in the student forward")
    unit = F.normalize(states[0].float(), dim=-1)
    scores = (unit[1:] @ unit[0]) / TEMPERATURE
    return logits, -F.log_softmax(scores, dim=0)[evidence["positive"]].mean()


def probe_gradient(model, public, response, first, last, evidence, forward):
    """Use an independent graph and replay dropout exactly in the training pass."""
    import math
    import torch

    name, parameter = next((n, p) for n, p in reversed(list(model.named_parameters()))
                           if p.requires_grad and ".lora_B." in n)
    devices = [parameter.device.index] if parameter.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        with torch.autograd.graph.save_on_cpu(pin_memory=True), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, aux = student_forward(model, public, response, first, last, evidence, forward)
        del logits
        gradient, = torch.autograd.grad(aux, parameter)
        norm = gradient.float().norm().item()
        if not (0 < norm < math.inf):
            raise ValueError("Citation supervision did not reach the student adapter")
        return {"parameter": name, "unweighted_gradient_norm": norm, "evidence_nll": aux.detach().item()}
