"""No network. Four teacher views replay the same archived student trajectory."""

import hashlib, json, sys, zipfile
from pathlib import Path


def objective(z, y, ref, mask, early):
    import torch

    if ref is None:
        w = z.new_tensor(mask, dtype=torch.float32)
        assert w[-1] and len(w) == len(y) and w.sum() > 1
        ce = torch.nn.functional.cross_entropy(z.float(), y, reduction="none")
        return (w * ce).sum() / w.sum(), w / w.sum()
    assert not ref.requires_grad and ref.shape == z.shape and early in (1, 3)
    t = ref.float().log_softmax(-1)
    w = t.new_ones(len(y))
    w[:8] = early
    return (
        w * (t.exp() * (t - z.float().log_softmax(-1))).sum(-1)
    ).sum() / w.sum(), w / w.sum()


def emit(key, x):
    with Path("result", key + ".jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(x, ensure_ascii=False, allow_nan=False), file=f)


def main():
    import torch

    out = Path("result")
    out.mkdir()
    (out / "started.txt").write_text("start")
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    for f, d in cfg["inputs"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == d
    with zipfile.ZipFile("code.zip") as z:
        assert all(
            (
                n.startswith("scripts/")
                or n in ("pa_opsd_collator.py", "opsd_trainer.py", "data_collator.py")
            )
            and ".." not in n
            and n.endswith(".py")
            for n in z.namelist()
        )
        z.extractall()
    from scripts.experiments.study_cards.plan_a import train as tr, warm
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from transformers import AutoTokenizer

    model_dir, parent = map(Path, sys.argv[1:3])
    mode = cfg["mode"]
    arm = cfg["arm"]
    assert mode in ("pilot", "forward", "short", "formal") and arm in (
        "replay",
        "citation",
        "phrase",
        "both",
        "uniform",
        "optional",
        "original",
        "no_opener",
    )
    assert (mode in ("pilot", "forward")) == (arm == "replay")
    assert warm.validate(parent) == cfg["parent"]
    data = [json.loads(l) for l in Path("tasks.jsonl").read_text("utf8").splitlines()]
    assert len(data) == 420
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    net = tr.op.baseline.new_student(model_dir)
    reduce_mlp_peak(net, training_only=True)
    sft = arm in ("citation", "phrase", "both")
    if mode == "short" and sft:
        data = [
            data[0],
            data[1],
            next(
                r
                for r in data
                if 0 in r["mask"]["phrase"] and 0 not in r["mask"]["citation"]
            ),
            next(
                r
                for r in data
                if 0 in r["mask"]["phrase"] and 0 in r["mask"]["citation"]
            ),
        ]
    if not sft:
        warm.initialize(net, parent)
        warm.audit(net, parent, initial=True)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    params = [p for p in net.parameters() if p.requires_grad]
    assert all(
        ".default." in n and "lora_" in n
        for n, p in net.named_parameters()
        if p.requires_grad
    )
    assert len(params) == 392
    n = 0
    if arm == "replay":
        net.eval()
        with torch.no_grad():
            for i, r in enumerate(data[:4] if mode == "pilot" else data):
                y = r["y"]
                ref = None
                info = {}
                cache = {}
                for k in ("public", "original", "no_opener", "optional"):
                    p = r["views"][k]
                    if tuple(p) in cache:
                        info[k] = info[cache[tuple(p)]]
                        continue
                    z = tr.frozen(net, p, y).float()
                    assert len(z) == len(y) and not z.requires_grad
                    t = z.log_softmax(-1)
                    if ref is None:
                        ref = t
                    pos = torch.arange(len(y), device=t.device)
                    kl = (t.exp() * (t - ref)).sum(-1)
                    info[k] = dict(
                        offset=len(p) - 1,
                        logp=t[pos, y].tolist(),
                        best=t.argmax(-1).tolist(),
                        kl=kl.tolist(),
                    )
                    cache[tuple(p)] = k
                    del t, z
                emit("replay", dict(idx=i, views=info))
                if i % 20 == 0:
                    print(i, flush=True)
        warm.audit(net, parent, initial=True)
        changes = 0
    else:
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
        for i in range(0, 4 if mode == "short" else len(data), 4):
            batch = data[i : i + 4]
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(42 + i)
            ps = [r["views"]["public"] for r in batch]
            seq = (
                [r["gold"] for r in batch]
                if sft
                else tr.bridge.sample(net, tok, ps, 64, False)
            )
            for j, (x, p, s) in enumerate(zip(batch, ps, seq, strict=True)):
                v = "original" if arm == "uniform" else arm
                teacher = p if sft else x["views"][v]
                ref = tr.frozen(net, teacher, s)
                net.train()
                z = tr.op.logits(net, p, s)
                z.retain_grad()
                y = torch.tensor(s, device=z.device)
                loss, w = objective(
                    z,
                    y,
                    None if sft else ref,
                    x["mask"].get(arm),
                    1 if arm == "uniform" else 3,
                )
                (loss / 4).backward()
                with torch.no_grad():
                    expected = z.float().softmax(-1)
                    if sft:
                        expected[torch.arange(len(s), device=z.device), y] -= 1
                    else:
                        expected -= ref.float().softmax(-1)
                    expected *= w[:, None] / 4
                    err = ((z.grad.float() - expected).norm() / expected.norm()).item()
                    assert err < 0.02 and (not sft or (z.grad[w == 0] == 0).all())
                    if j == 0:
                        anchor = (p, teacher, s, ref.cpu(), z.detach().cpu())
                    emit(
                        "traces",
                        dict(
                            idx=x["idx"],
                            tokens=s,
                            weights=w.tolist(),
                            loss=loss.item(),
                            grad=z.grad.float().norm(dim=-1).tolist(),
                            error=err,
                            offset=len(p) - 1,
                        ),
                    )
                del ref, z, expected, loss
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1, error_if_nonfinite=True
            ).item()
            assert norm > 0
            opt.step()
            n += 1
            p, t, s, ref, old = anchor
            with torch.no_grad():
                assert torch.equal(tr.frozen(net, t, s).cpu(), ref)
                delta = (
                    (tr.op.logits(net, p, s).cpu().float() - old.float()).norm().item()
                )
                assert delta > 0
            emit("steps", dict(step=n, grad=norm, delta=delta, frozen=True))
        norms = (
            tr.op.baseline.update_norms(net) if sft else warm.audit(net, parent, False)
        )
        changes = sum(v["frobenius"] > 0 for v in norms.values())
        assert changes == 196
        net.eval()
        if mode == "formal":
            net.save_pretrained(out / "adapter", selected_adapters=["default"])
        for x in data[:4]:
            p = x["views"]["public"]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t = torch.tensor([p], device="cuda")
                z = net.generate(
                    t,
                    attention_mask=torch.ones_like(t),
                    max_new_tokens=192,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.eos_token_id,
                )[0, len(p) :].tolist()
            emit(
                "outputs",
                dict(
                    idx=x["idx"],
                    tokens=z,
                    content=tok.decode(z, skip_special_tokens=True),
                ),
            )
    (out / "done.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                arm=arm,
                updates=n,
                changed=changes,
                api=0,
                bind=hashlib.sha256(Path("bind.json").read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
