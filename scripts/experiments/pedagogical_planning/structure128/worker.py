"""Qwen full-vocabulary supervised LoRA. No reference labels in evaluation inputs."""

import hashlib, json, sys, traceback, time
from pathlib import Path
from contextlib import nullcontext
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

out = Path("result")


def save(path, x):
    with (out / path).open("x", encoding="utf8") as f:
        json.dump(x, f, ensure_ascii=False, allow_nan=False)


def line(path, x):
    with (out / path).open("a", encoding="utf8") as f:
        print(json.dumps(x, ensure_ascii=False, allow_nan=False), file=f)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text("utf8"))


def norm(params):
    return (
        sum(
            p.grad.detach().float().square().sum() for p in params if p.grad is not None
        )
        .sqrt()
        .item()
    )


def run(base):
    cfg = read("config.json")
    assert (
        torch.cuda.is_bf16_supported() and torch.cuda.device_count() == 1 and __debug__
    )
    for p, d in cfg["files"].items():
        assert sha(p) == d, p
    for p, d in read("pin.json")["verified"].items():
        assert sha(base / p) == d, p
    seed = cfg["seed"]
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    assert tok.eos_token_id == 151645
    net = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    net = prepare_model_for_kbit_training(
        net,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    net.get_input_embeddings().to(torch.bfloat16)
    net.get_output_embeddings().to(torch.bfloat16)
    net = get_peft_model(
        net,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    # The feed-forward network operates independently on each token. Checkpoint
    # short blocks so a long student's history fits during backward on a 4090.
    from torch.utils.checkpoint import checkpoint

    def chunked(original):
        def forward(hidden):
            if hidden.size(1) <= 8192 or not torch.is_grad_enabled():
                return original(hidden)
            return torch.cat(
                [
                    checkpoint(original, block, use_reentrant=False)
                    for block in hidden.split(2048, dim=1)
                ],
                dim=1,
            )

        return forward

    for layer in net.get_base_model().model.layers:
        layer.mlp.forward = chunked(layer.mlp.forward)
    net.config.use_cache = False
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    assert len(params) == 224 and all(".lora_" in n for n in params)
    base_version = {
        n: p._version for n, p in net.named_parameters() if not p.requires_grad
    }
    before = {n: p.detach().clone() for n, p in params.items()}

    def signature():
        h = hashlib.sha256()
        for n, p in sorted(params.items()):
            h.update(n.encode())
            h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()

    initial = signature()
    save(
        "start.json",
        dict(
            cfg=cfg,
            layers=list(params),
            initial=initial,
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
        ),
    )
    train = read("train.json")
    test = read("test.json")
    if cfg.get("resume"):
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(net, load_file("parent.safetensors"))
        assert signature() == cfg["resume"]
        initial = signature()
        before = {n: p.detach().clone() for n, p in params.items()}
        save("parent.json", dict(initial=initial))
    assert not {v["i"] for v in train} & {v["i"] for v in test}
    assert all(set(v) == {"i", "task", "prompt"} for v in test)

    @torch.no_grad()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def predict(step):
        net.eval()
        # Compare entire candidate strings under the same public prompt, before an explanation.
        for r in test:
            labels = (
                ["同构", "变式", "步骤"] if r["task"] == "relation" else ["甲", "乙"]
            )
            tails = [tok.encode(a + "\n", add_special_tokens=False) for a in labels]
            length = max(map(len, tails))
            x = torch.tensor(
                [r["prompt"] + a + [151643] * (length - len(a)) for a in tails],
                device="cuda",
            )
            z = (
                net(input_ids=x[:, :-1], logits_to_keep=length, use_cache=False)
                .logits.float()
                .log_softmax(-1)
            )
            scores = {
                k: sum(float(z[j, t, u]) for t, u in enumerate(tail))
                for j, (k, tail) in enumerate(zip(labels, tails))
            }
            line(
                "rank.jsonl",
                dict(i=r["i"], task=r["task"], step=step, scores=scores, tails=tails),
            )
        for j in range(0, len(test), 12):
            batch = test[j : j + 12]
            length = max(len(r["prompt"]) for r in batch)
            x = torch.tensor(
                [[151643] * (length - len(r["prompt"])) + r["prompt"] for r in batch],
                device="cuda",
            )
            n = 96
            assert x.size(1) + n <= 32768
            y = net.generate(
                input_ids=x,
                attention_mask=x.ne(151643).long(),
                do_sample=False,
                use_cache=True,
                max_new_tokens=n,
                eos_token_id=151645,
                pad_token_id=151643,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            for r, t in zip(batch, y[:, length:].tolist(), strict=True):
                if 151645 in t:
                    t = t[: t.index(151645) + 1]
                line(
                    "outputs.jsonl",
                    dict(
                        step=step,
                        i=r["i"],
                        task=r["task"],
                        tokens=t,
                        ended=t[-1] == 151645,
                        text=tok.decode(t[:-1] if t[-1] == 151645 else t),
                    ),
                )
            print("read", step, j, len(batch), flush=True)

    if cfg["before"]:
        predict(0)
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], weight_decay=0)
    net.train()

    def losses(r):
        prompt, t, mask = r["prompt"], r["tokens"], r["mask"]
        assert len(mask) == len(t) and t[-1] == 151645 and len(t) + len(prompt) <= 32768
        x = torch.tensor([prompt + t[:-1]], device="cuda")
        ctx = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if x.size(1) > 5000
            else nullcontext()
        )
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            logits = (
                net(input_ids=x, logits_to_keep=len(t), use_cache=False)
                .logits[0]
                .float()
            )
        assert logits.size(0) == len(t)
        ce = F.cross_entropy(logits, torch.tensor(t, device="cuda"), reduction="none")
        ids = torch.tensor(mask, device="cuda")
        losses = {k: ce[ids == j].mean() for j, k in enumerate(r["fields"])}
        if cfg.get("trace_labels") and r["task"] == "official":
            k = mask.index(r["fields"].index("diagnosis"))
            starts = list(cfg["trace_labels"].values())
            assert len(set(starts)) == 4 and t[k] in starts
            z = logits[k].detach()
            line("decision.jsonl", dict(i=r["i"], step=step, k=k,
                position=len(prompt)+k-1, target=t[k], top=int(z.argmax()),
                logits=z[starts].tolist(), ce=float(ce[k].detach())))
            if cfg["short"]:
                def check_first(d):
                    line("first_grad.jsonl",dict(i=r["i"],grad=d[k,starts].tolist()))
                logits.register_hook(check_first)
        if cfg["short"] and r["task"] == "official":

            def inspect_grad(d):
                g = {k: d[ids == j].norm().item() for j, k in enumerate(r["fields"])}
                assert min(g.values()) > 0
                line("direct.jsonl", dict(i=r["i"], grad=g))

            logits.register_hook(inspect_grad)
        assert all(torch.isfinite(z) for z in losses.values())
        return losses

    step = 0
    assert len(train) % cfg["accum"] == 0
    if cfg.get("checkpoint"):
        Path("snapshots").mkdir()
    if cfg.get("restart"):
        saved = torch.load(cfg["restart"],map_location="cpu",weights_only=True)
        assert saved["data"]==cfg["files"]["train.json"] and saved["initial"]==initial
        assert saved["opts"]==[cfg[k] for k in ("lr","accum","seed")]
        assert list(saved["weights"])==list(params)
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(saved["weights"][n])
        opt.load_state_dict(saved["optimizer"])
        step=saved["step"]
        assert signature()==saved["signature"] and 0<step<=len(train)//cfg["accum"]
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["gpu"])
        for name,records in saved["logs"].items():
            assert name in ("decision","steps","loss")
            for v in records:
                line(name+".jsonl",v)
        save("restored.json",dict(step=step,signature=signature()))
        del saved
    start = time.monotonic()
    for j, r in enumerate(train):
        if j<step*cfg["accum"]:
            continue
        parts = losses(r)
        if cfg["short"] and r["task"] != "official":
            assert j != 1 or train[0]["task"] != r["task"]
            for k, v in parts.items():
                grads = torch.autograd.grad(
                    v, list(params.values()), retain_graph=True, allow_unused=False
                )
                g = sum(z.detach().float().square().sum() for z in grads).sqrt().item()
                assert g > 0
                line("grads.jsonl", dict(i=r["i"], field=k, lora_grad=g))
                del grads
        weights = r["weights"]
        total = sum(parts[k] * weights[k] for k in parts)
        (total / cfg["accum"]).backward()
        line(
            "loss.jsonl",
            dict(
                i=r["i"],
                task=r["task"],
                length=len(r["prompt"]),
                nt=len(r["tokens"]),
                loss={k: float(z.detach()) for k, z in parts.items()},
                total=float(total.detach()),
            ),
        )
        if (j + 1) % cfg["accum"] == 0:
            g = torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            ).item()
            assert g > 0
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = dict(
                step=step,
                rows=j + 1,
                seconds=time.monotonic() - start,
                grad=g,
                lr=opt.param_groups[0]["lr"],
                peak=torch.cuda.max_memory_allocated(),
            )
            line("steps.jsonl", rec)
            if cfg.get("checkpoint") and (step==1 or step%cfg["checkpoint"]==0):
                dest=Path("snapshots")/f"step{step:02d}.pt"
                tmp=dest.with_suffix(".pending")
                logs={k:[json.loads(z) for z in (out/(k+".jsonl")).read_text("utf8").splitlines()]
                      for k in ("decision","steps","loss")}
                torch.save(dict(weights={n:p.detach().cpu() for n,p in params.items()},
                    optimizer=opt.state_dict(),initial=initial,signature=signature(),step=step,
                    opts=[cfg[k] for k in ("lr","accum","seed")],data=cfg["files"]["train.json"],
                    cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),logs=logs),tmp)
                tmp.replace(dest)
                line("snapshots.jsonl",dict(step=step,file=str(dest),sha=sha(dest),signature=signature()))
            print(rec, flush=True)
    assert {
        n: p._version for n, p in net.named_parameters() if not p.requires_grad
    } == base_version
    delta = (
        sum((p.detach() - before[n]).float().square().sum() for n, p in params.items())
        .sqrt()
        .item()
    )
    final = signature()
    assert delta > 0 and final != initial
    net.save_pretrained(out / "adapter", safe_serialization=True)
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    with torch.no_grad():
        for p in params.values():
            p.zero_()
    set_peft_model_state_dict(net, load_file(out / "adapter/adapter_model.safetensors"))
    assert signature() == final

    def energy(a, b):
        return ((a @ a.T) * (b.T @ b)).sum()

    eff = 0.0
    for n, a in params.items():
        if ".lora_A." in n:
            b = n.replace(".lora_A.", ".lora_B.")
            eff += float(
                energy(
                    torch.cat([a.detach(), before[n]]).double(),
                    torch.cat([params[b].detach(), -before[b]], 1).double(),
                )
            )
    assert eff > 0
    save("reload.json", dict(effective_delta=2 * eff**0.5, reloaded=signature()))
    save(
        "update.json",
        dict(
            initial=initial, final=final, delta=delta, steps=step, base_unchanged=True
        ),
    )
    predict(step)
    assert signature() == final
    save("done.json", dict(n=len(test), steps=step, seconds=time.monotonic() - start))


if __name__ == "__main__":
    out.mkdir()
    try:
        run(Path(sys.argv[1]))
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
