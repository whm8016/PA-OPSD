"""Zero-step paired teacher replay. Stand-alone artifact executed in its own directory."""

import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decompose(student, teacher, seq, path):
    """Before any optimizer step. Gradients are analytic derivatives of the isolated KL."""
    assert (
        student.shape == teacher.shape
        and len(seq) == len(student)
        and not teacher.requires_grad
    )
    sl = student.float().log_softmax(-1)
    tl = teacher.float().log_softmax(-1)
    ps, pt = sl.exp(), tl.exp()
    per_kl = (pt * (tl - sl)).sum(-1)
    norm = (ps - pt).norm(dim=-1)
    token = torch.tensor(seq, device=teacher.device).unsqueeze(-1)
    tt = tl.gather(-1, token).squeeze(-1)
    w = torch.ones_like(per_kl)
    w[:8] = 3
    w = w / w.sum()
    assert (
        torch.isfinite(torch.stack([per_kl, norm, tt])).all() and per_kl.min() > -0.001
    )
    digit = []
    for rec in path:
        j = rec["index"]
        assert seq[j] == rec["observed"]
        ok = rec["valid"]
        digit.append(
            {
                "index": j,
                "ids": ok,
                "raw": teacher[j, ok].float().tolist(),
                "mass": pt[j, ok].sum().item(),
                "public": ps[j, ok].sum().item(),
            }
        )
    return {
        "kl": per_kl.tolist(),
        "raw_grad_norm": norm.tolist(),
        "sampled_logp": tt.tolist(),
        "fkl": (per_kl * w).sum().item(),
        "equal_fkl": per_kl.mean().item(),
        "digits": digit,
    }


def contrast(last, right, wrong):
    assert right != wrong and last.ndim == 1
    vals = last.float()
    logp = vals.log_softmax(-1)
    assert torch.isfinite(logp[[right, wrong]]).all()
    return {
        "yes": vals[right].item(),
        "no": vals[wrong].item(),
        "logp": logp[[right, wrong]].tolist(),
        "margin": (vals[right] - vals[wrong]).item(),
        "top": int(vals.argmax().item()),
    }


def main():
    from transformers import AutoTokenizer

    assert __debug__
    out = Path("result")
    out.mkdir()
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    assert cfg["arm"] == "probe"
    assert all(digest(k) == v for k, v in cfg["sha"].items())
    with zipfile.ZipFile("code.zip") as z:
        assert all(
            ".." not in n and not n.startswith("/") and n.endswith(".py")
            for n in z.namelist()
        )
        z.extractall()
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.study_cards.plan_a import train as tr
    from scripts.experiments.study_cards.plan_a import warm

    model, parent = map(Path, sys.argv[1:])
    assert warm.validate(parent) == cfg["parent"] and torch.cuda.is_bf16_supported()
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    net = tr.op.baseline.new_student(model)
    reduce_mlp_peak(net, training_only=True)
    warm.initialize(net, parent)
    for mod in net.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    warm.audit(net, parent, initial=True)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    torch.use_deterministic_algorithms(True)
    assert sum(p.requires_grad for p in net.parameters()) == 392
    net.eval()
    rows = [json.loads(l) for l in Path("probe.jsonl").read_text("utf8").splitlines()]
    assert len(rows) == 128
    if cfg["smoke"]:
        rows = rows[:4]
    start = time.time()
    unique = 0
    before = None
    with torch.no_grad():
        first = rows[0]
        p0 = tr.op.ids(tok, first["messages"]["public"])
        s0 = first["trajectory"]
        net.requires_grad_(False)
        before = tr.op.logits(net, p0, s0).cpu()
        net.set_adapter("snapshot")
        net.requires_grad_(False)
        net.eval()
        assert net.active_adapter == "snapshot" and not any(
            p.requires_grad for p in net.parameters()
        )
        for j, x in enumerate(rows):
            seq = x["trajectory"]
            choice = x["choice"]
            pre = choice["tokens"]
            assert pre == ids(choice["prefix"])
            assert ids(choice["prefix"] + choice["yes"]) == pre + [choice["right"]]
            assert ids(choice["prefix"] + choice["no"]) == pre + [choice["wrong"]]
            prompts = {a: tr.op.ids(tok, m) for a, m in x["messages"].items()}
            assert (
                list(prompts) == cfg["arms"]
                and prompts["public"] == x["archived_public"]
            )
            cache = {}
            baseline = None
            for a, p in prompts.items():
                assert (
                    len(p) == x["lengths"][a]
                    and len(p) + max(len(seq), len(pre) + 1) <= 32768
                )
                key = tuple(p)
                if key not in cache:
                    logits = tr.op.logits(net, p, seq)
                    if a == "public":
                        baseline = logits
                        if j == 0:
                            assert torch.equal(before, logits.cpu())
                    # logits() only gets prompt + response[:-1]. A one-item placeholder never enters the model.
                    branch = tr.op.logits(net, p + pre, [tok.eos_token_id])[-1]
                    metrics = decompose(baseline, logits, seq, x["citation"]["path"])
                    metrics["choice"] = contrast(
                        branch, choice["right"], choice["wrong"]
                    )
                    cache[key] = (a, metrics)
                    unique += 1
                    del logits, branch
                src, stats = cache[key]
                tr.append(
                    out / "scores.jsonl",
                    dict(
                        id=x["id"],
                        arm=a,
                        source=src,
                        prompt=p,
                        row=j,
                        trajectory=seq,
                        math_prefix=pre,
                        **stats,
                    ),
                )
            del baseline, cache
            if j < 4 or (j + 1) % 8 == 0:
                print(
                    j + 1, len(rows), unique, round(time.time() - start, 2), flush=True
                )
        assert torch.equal(before, tr.op.logits(net, p0, s0).cpu())
        net.set_adapter("default")
        net.eval()
        assert torch.equal(before, tr.op.logits(net, p0, s0).cpu())
    warm.audit(net, parent, initial=True)
    assert not any(p.grad is not None for p in net.parameters())
    done = {
        "arm": "probe",
        "smoke": cfg["smoke"],
        "seed": 42,
        "steps": 0,
        "updates": 0,
        "backwards": 0,
        "trainable_during_probe": 0,
        "teacher": warm.validate(parent),
        "first_logits_equal": True,
        "n": len(rows),
        "arms": cfg["arms"],
        "unique": unique,
        "forwards": 2 * unique + 3,
        "api": 0,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "peak": torch.cuda.max_memory_allocated(),
        "seconds": time.time() - start,
        "scores_sha": digest(out / "scores.jsonl"),
        "bind": digest("bind.json"),
    }
    (out / "done.json").write_text(
        json.dumps(done, ensure_ascii=False, allow_nan=False), "utf8"
    )
    print(done, flush=True)


if __name__ == "__main__":
    main()
