"""Replay only the original, deterministic one-token projections on a dedicated stream.

All prompts, KV updates, attention, generation and sampling stay in the archived code.
Graphs are never called from the teacher, training forward, or the backward pass.
"""
import json
import time
import torch


class Projection:
    def __init__(self, module, pool):
        self.orig = module.forward
        self.pool = pool
        self.graph = None
        self.seen = 0
        self.equal = None

    def __call__(self, h):
        if h.ndim != 3 or h.shape[:2] != (4, 1):
            return self.orig(h)
        assert not torch.is_grad_enabled() and h.is_cuda and not h.requires_grad
        # Recheck the first decode of EVERY batch. This also detects stale LoRA casts
        # after an optimizer update. All 140 projections must match exactly.
        if not self.seen:
            expected = self.orig(h)
        if self.graph is None:
            self.input = torch.empty_like(h)
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin(pool=self.pool)
            try:
                self.output = self.orig(self.input)
            finally:
                self.graph.capture_end()
        assert h.shape == self.input.shape and h.dtype == self.input.dtype
        self.input.copy_(h)
        self.graph.replay()
        result = self.output.clone()
        if not self.seen:
            self.equal = (expected == result).all()
        self.seen += 1
        return result


def projections(base):
    for layer in base.model.layers:
        attn = layer.self_attn
        yield from (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, layer.mlp)


class Decode:
    def __init__(self, net, base, out):
        self.native = net.generate
        self.net = net
        self.out = out
        self.layers = list(projections(base))
        assert len(set(self.layers)) == 140
        self.key = None
        self.blocks = []
        self.stream = torch.cuda.Stream()

    def clear(self):
        if self.blocks:
            torch.cuda.synchronize()
            self.blocks = []
            self.key = None
            torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(self, ids, **kw):
        assert not self.net.training and ids.is_cuda
        assert kw["use_cache"] and kw["max_new_tokens"] == 192
        assert torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16
        if len(ids) != 4:
            return self.native(ids, **kw)
        start = time.monotonic()
        active = self.net.active_adapter
        assert active in ("default", "test")
        key = (active, torch.is_inference_mode_enabled())
        pointers = [v.data_ptr() for n,v in self.net.named_parameters()
                    if "."+active+"." in n and ".lora_" in n]
        assert len(pointers) == 392
        if key != self.key:
            self.clear()
            pool = torch.cuda.graph_pool_handle()
            self.blocks = [Projection(m,pool) for m in self.layers]
            self.pointers, self.key = pointers, key
        assert self.pointers == pointers
        for m, b in zip(self.layers, self.blocks, strict=True):
            assert m.forward == b.orig
            b.seen, b.equal = 0, None
            m.forward = b
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                seq = self.native(ids, **kw)
                calls = seq.shape[1] - ids.shape[1] - 1
                assert all(b.seen == calls for b in self.blocks)
                if calls:
                    assert bool(torch.stack([b.equal for b in self.blocks]).all())
                assert self.net.active_adapter == active
        finally:
            current.wait_stream(self.stream)
            for m, b in zip(self.layers, self.blocks, strict=True):
                m.forward = b.orig
        seq.record_stream(current)
        rec = dict(active=active, inference=key[1], sample=kw["do_sample"], batch=4,
                   replayed=calls, exact=140 if calls else 0, wall=time.monotonic()-start)
        with (self.out/"replay.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(rec), file=f)
        print("decode", rec, flush=True)
        return seq


def enable(net, base, out):
    bank = Decode(net, base, out)
    net.generate = bank.generate
    return bank
