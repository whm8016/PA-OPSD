"""Frozen SFT420, one forced next token, then public-only greedy continuation.

The core26 p0 launcher supplies the attested model and calls run. No model
imports or network access are required for verify(). All positions are
zero-based in the original generated response, never in a re-encoded string.
"""
import json
import math
import time


LIMIT = 192
STOPS = {151643, 151645}
ARMS = "ABC"
FIELDS = {"A": ("public", "prompt"), "B": ("old_teacher", "old_teacher_tokens"),
          "C": ("teacher", "teacher_tokens")}
POINTS = ("history", "math", "question")
COPIED = ("i", "id", "qid", "prompt", "old_teacher_tokens", "teacher_tokens",
          "tokens", "response", "points")


def _check_row(x, tok):
    s = x["tokens"]
    assert 0 < len(s) <= LIMIT and STOPS.isdisjoint(s[:-1])
    assert s[-1] in STOPS or len(s) == LIMIT
    assert set(x["points"]) == set(POINTS)
    if tok is not None:
        assert tok.decode(s, skip_special_tokens=True) == x["response"]
    for k in x["points"].values():
        if k is not None:
            assert type(k) is int and 0 <= k < len(s) and s[k] not in STOPS
    for msg, field in FIELDS.values():
        assert x[field] and len(x[field]) + LIMIT <= 32768
        if msg != "public":
            assert x[msg][0] == x["public"][0] and x[field] != x["prompt"]
            assert x[msg][1]["content"].startswith(x["public"][1]["content"])
    assert x["teacher_tokens"] != x["old_teacher_tokens"]


def _stats(logits, original):
    """Common full vocabulary, including every top-1 candidate and the draft token."""
    import torch
    z = torch.stack([logits[c] for c in ARMS]).double()
    assert z.ndim == 2 and not z.requires_grad and torch.isfinite(z).all()
    log_z = z.logsumexp(-1)
    lp = z - log_z[:, None]
    p = lp.exp()
    assert (p.sum(-1) - 1).abs().max().item() < 1e-10
    best = z.argmax(-1).tolist()  # tie-break by the lowest token ID
    anchors = sorted(set(best + [original]))
    result = {}
    for i, c in enumerate(ARMS):
        # topk can return a different first token than argmax on a BF16 tie.
        others = [j for j in z[i].topk(min(6, z.size(-1))).indices.tolist() if j != best[i]]
        top = [best[i]] + others[:4]
        def stats(js):
            return [dict(token=j, logit=a, p=b) for j, a, b in
                    zip(js, z[i, js].tolist(), p[i, js].tolist(), strict=True)]
        result[c] = dict(candidate=best[i], top=stats(top), anchors=stats(anchors),
                         logZ=log_z[i].item(), vocab=z.size(-1),
                         kl=(p[i] * (lp[i] - lp[0])).sum().item(),
                         grad_norm=(p[0] - p[i]).norm().item())
    return result


class _Budget:
    """Per-item stop after prefix + forced token + continuation reaches 192."""
    def __init__(self, width, limits):
        self.width, self.limits = width, limits

    def __call__(self, input_ids, scores, **kwargs):
        return self.limits <= input_ids.size(1) - self.width


def _continue(net, tok, jobs):
    """jobs maps (public prompt, prefix including forced token) to result sinks."""
    import torch
    assert net.active_adapter == "default" and not net.training
    device = next(net.parameters()).device

    def finish(key, tail):
        s = list(key[1]) + tail
        assert len(s) <= LIMIT and STOPS.isdisjoint(s[:-1])
        assert len(s) == LIMIT or s[-1] in STOPS
        body = tok.decode(s, skip_special_tokens=True)
        for variant in jobs[key]:
            variant.update(tokens=s, content=body, stop=s[-1] in STOPS)

    active = []
    for key in jobs:
        if key[1][-1] in STOPS or len(key[1]) == LIMIT:
            finish(key, [])
        else:
            active.append(key)
    active.sort(key=lambda pair: (len(pair[1]), len(pair[0])))
    for i in range(0, len(active), 8):
        keys = active[i:i+8]
        limits = [LIMIT-len(s) for _, s in keys]
        width = max(len(p)+len(s) for p, s in keys)
        assert width + max(limits) <= 32768
        inputs = torch.full((len(keys), width), tok.eos_token_id,
                            dtype=torch.long, device=device)
        mask = torch.zeros_like(inputs)
        for j, (p, s) in enumerate(keys):
            n = len(p) + len(s)
            inputs[j, -n:] = torch.tensor(p+s, device=device)
            mask[j, -n:] = 1
        stop = _Budget(width, torch.tensor(limits, device=device))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            seq = net.generate(inputs, attention_mask=mask, max_new_tokens=max(limits),
                               stopping_criteria=[stop], do_sample=False, use_cache=True,
                               pad_token_id=tok.eos_token_id)
        assert torch.equal(seq[:, :width], inputs)
        for key, tail, cap in zip(keys, seq[:, width:].tolist(), limits, strict=True):
            end = next((j+1 for j, t in enumerate(tail[:cap]) if t in STOPS), cap)
            assert len(tail) >= end and all(t == tok.eos_token_id for t in tail[end:])
            finish(key, tail[:end])


def _block(net, tok, rows, stops, op):
    """One causal read at each distinct prefix. Never feed the suffix to the model."""
    out = []
    slots = {}
    for x in rows:
        _check_row(x, tok)
        for msg, field in FIELDS.values():
            assert op.ids(tok, x[msg]) == x[field]
        item = {k: x[k] for k in COPIED}
        item.update(stops=stops, probes={})
        for label in POINTS:
            pos = x["points"][label]
            if pos is None:
                item["probes"][label] = None
                continue
            slot = slots.setdefault((x["i"], pos), dict(
                pos=pos, original=x["tokens"][pos], pre=x["tokens"][:pos], logits={}))
            item["probes"][label] = slot
        out.append(item)
    # Both named adapters are independently checked against the same parent
    # by gpu.py. Use snapshot for all three scoring conditions. Only the input
    # changes. default is restored for every continuation and post-run audit.
    assert net.active_adapter == "default"
    try:
        net.set_adapter("snapshot")
        net.requires_grad_(False)
        net.eval()
        assert net.active_adapter == "snapshot" and not any(p.requires_grad for p in net.parameters())
        for item in out:
            for pos in sorted(set(item["points"].values()) - {None}):
                slot = slots[item["i"], pos]
                for c, (_, field) in FIELDS.items():
                    prefix = item[field] + slot["pre"]
                    # op.logits supplies prompt + response[:-1] and keeps only
                    # the last logit row when response is a singleton.
                    z = op.logits(net, prefix, [slot["original"]])
                    assert z.ndim == 2 and z.shape[0] == 1 and not z.requires_grad
                    slot["logits"][c] = z[0].detach().clone()
    finally:
        net.set_adapter("default")
        net.eval()
    jobs = {}
    for item in out:
        for pos in sorted(set(item["points"].values()) - {None}):
            slot = slots[item["i"], pos]
            slot["variants"] = _stats(slot.pop("logits"), slot["original"])
            for v in slot["variants"].values():
                key = (tuple(item["prompt"]), tuple(slot["pre"] + [v["candidate"]]))
                jobs.setdefault(key, []).append(v)
    _continue(net, tok, jobs)
    assert all(p.grad is None for p in net.parameters())
    return out


def verify(rows, results, tok=None):
    """No torch dependency. Check panel alignment, top tokens, budgets and reuse."""
    assert __debug__ and len(rows) == len(results) > 0
    assert len({x["i"] for x in rows}) == len({x["id"] for x in rows}) == len(rows)
    report = dict(n=len(rows), steps=0, api=0, active={}, changed_ab={}, changed_ac={},
                  changed_bc={}, branches=0)
    for key in ("active", "changed_ab", "changed_ac", "changed_bc"):
        report[key] = dict.fromkeys(POINTS, 0)
    for x, y in zip(rows, results, strict=True):
        _check_row(x, tok)
        assert all(x[k] == y[k] for k in COPIED)
        assert set(y["stops"]) == STOPS and set(y["probes"]) == set(POINTS)
        seen, outputs = {}, {}
        for label, pos in x["points"].items():
            slot = y["probes"][label]
            if pos is None:
                assert slot is None
                continue
            report["active"][label] += 1
            assert seen.setdefault(pos, slot) == slot
            assert slot["pos"] == pos and slot["pre"] == x["tokens"][:pos]
            assert slot["original"] == x["tokens"][pos]
            vs = slot["variants"]
            assert set(vs) == set(ARMS)
            anchors = {v["candidate"] for v in vs.values()} | {slot["original"]}
            for a, b in ("AB", "AC", "BC"):
                report["changed_"+(a+b).lower()][label] += int(vs[a]["candidate"] != vs[b]["candidate"])
            for c, v in vs.items():
                cand, seq = v["candidate"], v["tokens"]
                assert v["top"][0]["token"] == cand
                assert [t["token"] for t in v["anchors"]] == sorted(anchors)
                assert v["top"][0] in v["anchors"]
                assert len(v["top"]) == len({t["token"] for t in v["top"]}) == min(v["vocab"], 5)
                for t in v["top"] + v["anchors"]:
                    assert 0 <= t["token"] < v["vocab"] and t["logit"] <= v["top"][0]["logit"]
                    assert math.isclose(t["p"], math.exp(t["logit"] - v["logZ"]), rel_tol=1e-8, abs_tol=1e-13)
                assert all(u["logit"] >= w["logit"] for u, w in zip(v["top"], v["top"][1:]))
                assert -1e-10 <= v["kl"] < math.inf and 0 <= v["grad_norm"] <= math.sqrt(2)+1e-10
                if c == "A":
                    assert v["kl"] == v["grad_norm"] == 0
                assert seq[:pos+1] == slot["pre"]+[cand] and len(seq) <= LIMIT
                assert STOPS.isdisjoint(seq[:-1]) and v["stop"] == (seq[-1] in STOPS)
                assert v["stop"] or len(seq) == LIMIT
                if tok is not None:
                    assert v["content"] == tok.decode(seq, skip_special_tokens=True)
                assert outputs.setdefault((pos, cand), (seq, v["content"])) == (seq, v["content"])
        report["branches"] += len(outputs)
    return report


def run(net, tok, rows, out):
    import torch
    from scripts.experiments.study_cards.plan_a import train as tr
    assert __debug__ and len(rows) in (4, 128)
    assert len({x["id"] for x in rows}) == len({x["i"] for x in rows}) == len(rows)
    net.eval()
    stops = list(net.generation_config.eos_token_id)
    assert set(stops) == STOPS and tok.eos_token_id == 151645
    tic = time.monotonic()
    with torch.no_grad(), (out / "scores.jsonl").open("x", encoding="utf8") as f:
        for i in range(0, len(rows), 4):
            batch = rows[i:i+4]
            results = _block(net, tok, batch, stops, tr.op)
            audit = verify(batch, results, tok)
            for item in results:
                print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=f)
            f.flush()
            print("probe", i+len(batch), audit["branches"], round(time.monotonic()-tic, 1), flush=True)
