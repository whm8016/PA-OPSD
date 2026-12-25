"""Qwen full-vocabulary supervised LoRA. No reference labels in evaluation inputs."""

import hashlib, json, sys, traceback, time
from pathlib import Path
from contextlib import nullcontext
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
    assert not {v["i"] for v in train} & {v["i"] for v in test}
    assert all(set(v) == {"i", "task", "prompt"} for v in test)

    @torch.no_grad()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def predict(step):
        net.eval()
        for r in test:
            x = torch.tensor([r["prompt"]], device="cuda")
            n = 64 if r["task"] != "memory" else 384
            assert x.size(1) + n <= 32768
            y = net.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                use_cache=True,
                max_new_tokens=n,
                eos_token_id=151645,
                pad_token_id=151643,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            t = y[0, x.size(1) :].tolist()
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
            print("read", step, r["i"], r["task"], len(t), t[-1], flush=True)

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
        assert all(torch.isfinite(z) for z in losses.values())
        return losses

    step = 0
    assert len(train) % cfg["accum"] == 0
    start = time.monotonic()
    for j, r in enumerate(train):
        parts = losses(r)
        if cfg["short"] and (j < 2 or (cfg.get("gate") and j == 2)):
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
