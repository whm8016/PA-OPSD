"""Zero-update BF16 diagnostic readout. No supervised labels on device."""

import hashlib, json, os, sys, time, traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoModelForCausalLM, set_seed
from peft import PeftModel
from safetensors.torch import load_file

OUT = Path("result")


def read(p):
    return json.loads(Path(p).read_text("utf8"))


def sha(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def emit(f, row):
    with (OUT / f).open("a", encoding="utf8") as h:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=h)


@torch.inference_mode()
def main(base):
    cfg = read("config.json")
    for n, v in cfg["files"].items():
        assert sha(n) == v
    for n, v in read("pin.json")["verified"].items():
        assert sha(base / n) == v
    set_seed(42)
    net = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    net.requires_grad_(False)
    net.eval()
    if cfg["adapter"]:
        net = PeftModel.from_pretrained(
            net, ".", is_trainable=False, autocast_adapter_dtype=False
        )
        net.eval()
        sd = load_file("adapter_model.safetensors")
        actual = {
            k.replace(".default.weight", ".weight"): v
            for k, v in net.named_parameters()
            if ".lora_" in k
        }
        assert len(sd) == len(actual) == 224 and set(sd) == set(actual)
        assert all(torch.equal(sd[k].to(v.dtype), v.cpu()) for k, v in actual.items())
        dtype = str(next(iter(actual.values())).dtype)
        assert all(
            m.scaling["default"] == 2 for m in net.modules() if hasattr(m, "lora_A")
        )
        del sd
    else:
        dtype = None
    assert not any(p.requires_grad for p in net.parameters())
    raw = net.get_base_model() if cfg["adapter"] else net
    assert raw.config.model_type == "qwen2" and raw.config.num_hidden_layers == 28

    # No logits over history. Limit the peak of the pointwise MLP during prefill.
    def wrap(fun):
        def inner(x):
            if x.shape[1] <= 4096:
                return fun(x)
            return torch.cat([fun(block) for block in x.split(2048, dim=1)], dim=1)

        return inner

    for layer in raw.model.layers:
        layer.mlp.forward = wrap(layer.mlp.forward)
    starts = list(cfg["starts"].values())
    assert len(starts) == len(set(starts)) == 4

    def pref(seq, cache=None):
        x = torch.tensor([seq], device="cuda")
        return net(input_ids=x, use_cache=True, past_key_values=cache, logits_to_keep=1)

    def score(output):
        z = output.logits[0, -1].float()
        assert torch.isfinite(z).all()
        return dict(
            top=int(z.argmax()),
            logits=z[starts].tolist(),
            logp=z.log_softmax(-1)[starts].tolist(),
        )

    began = time.monotonic()
    emit(
        "run.jsonl",
        dict(torch=torch.__version__, adapter_dtype=dtype, config=cfg, frozen=True),
    )
    rows = read("cases.json")
    for j, r in enumerate(rows):
        assert set(r) == {"i", "context", "suffix"}
        n = len(r["context"])
        cache = pref(r["context"]).past_key_values
        assert cache.get_seq_length() == n
        scores = {}
        for name, seq in r["suffix"].items():
            assert 0 < len(seq) <= 32768 - n
            output = pref(seq, cache)
            assert output.past_key_values is cache
            scores[name] = score(output)
            cache.crop(n)
            assert cache.get_seq_length() == n
            del output
        del cache
        if cfg["short"]:
            direct = score(pref(r["context"] + r["suffix"]["gold"]))
            replay = scores["gold"]
            err = max(abs(a - b) for a, b in zip(direct["logits"], replay["logits"]))
            emit(
                "cache_test.jsonl",
                dict(i=r["i"], direct=direct, cached=replay, max_diff=err),
            )
            assert err <= 0.5
        emit(
            "trace.jsonl",
            dict(
                i=r["i"],
                scores=scores,
                seconds=time.monotonic() - began,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )
        if j % 10 == 0 or j + 1 == len(rows):
            print(
                j + 1,
                len(rows),
                round(time.monotonic() - began, 1),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    assert not any(p.grad is not None or p.requires_grad for p in net.parameters())
    emit("run.jsonl", dict(done=len(rows), updates=0, seconds=time.monotonic() - began))


if __name__ == "__main__":
    OUT.mkdir()
    try:
        main(Path(sys.argv[1]))
    except Exception:
        (OUT / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
