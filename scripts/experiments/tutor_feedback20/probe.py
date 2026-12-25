"""Frozen self-critic classification and paired, exact-prefix teacher comparisons."""

import math

import torch

try:
    from .core import (
        CHOICES,
        add_notice,
        inspect_claim,
        placement,
        review_chat,
        routing,
    )
except ImportError:  # Flat, hash-pinned GPU payload.
    from core import (
        CHOICES,
        add_notice,
        inspect_claim,
        placement,
        review_chat,
        routing,
    )


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def critic(tok, to_ids, score, claim):
    p = to_ids(tok, review_chat(claim))
    opts = [encode(tok, k) for k in CHOICES]
    assert len({k[0] for k in opts if len(k) == 1}) == 4
    # The final prompt token predicts the letter. The placeholder itself is never read.
    z = score(p, [opts[0][0]])[0].float()
    z = z[[k[0] for k in opts]]
    pred = CHOICES[int(z.argmax().item())]
    return dict(label=pred, values=z.tolist(), prompt=p, options=[k[0] for k in opts])


def evaluate(score, t, s, claim, loc):
    assert len(t) + len(s) <= 32768
    z = score(t, s)
    assert not z.requires_grad and len(z) == len(s) and z.shape[1] == 152064
    logp = z.float().log_softmax(-1)
    take = torch.tensor(s, device=z.device)
    observed = logp.gather(1, take[:, None]).flatten()
    res = dict(n=len(s), mean_log=observed.mean().item(), prompt=t, slot=None)
    if loc is None:
        return res
    pos, b = loc["pos"], loc["branch"]
    chosen, good = loc["sample"], loc["good"]
    actual = observed[pos : pos + len(loc["actual"])].sum().item()
    branch = logp[b]
    top = torch.topk(branch, 5)
    ev = dict(
        p_next=branch[good].logsumexp(0).exp().item(),
        p_sample=branch[chosen].exp().item(),
        fine_log={str(v): branch[v].item() for v in sorted(set([chosen] + good))},
        winner=top.indices[0].item(),
        top5=top.indices.tolist(),
        actual_log=actual,
        alternatives={},
    )
    del logp, branch, z
    # These alternatives share the prefix through '['. Beyond the branch they are
    # counterfactual, not additional sampled positions or direct gradients.
    for key, tokens in loc["alternative"].items():
        if key == claim["selected"]:
            value = actual
        else:
            alt = score(t + s[:pos], tokens)
            ix = torch.tensor(tokens, device=alt.device)
            value = alt.float().log_softmax(-1).gather(1, ix[:, None]).sum().item()
        ev["alternatives"][key] = value
    mass = math.fsum(math.exp(v) for v in ev["alternatives"].values())
    assert 0 <= mass <= 1.00001
    ev["p_id"] = mass
    ev["p_actual_id"] = math.exp(actual)
    res["slot"] = ev
    return res


@torch.no_grad()
def run(net, tok, tr, fit, replay, out):
    assert len(fit) == len(replay) in (4, 128)
    net.eval()
    net.set_adapter("snapshot")
    net.requires_grad_(False)

    def score(p, s):
        return tr.op.logits(net, p, s)

    try:
        for i, (row, past) in enumerate(zip(fit, replay, strict=True)):
            assert row["id"] == past["id"] and past["tokens"]
            assert past["prompt"] == tr.op.ids(tok, row["public"])
            s = past["tokens"]
            text = tok.decode(s)
            assert text == past["text"]
            claim = inspect_claim(row, text)
            loc = placement(claim, text, s, lambda a: encode(tok, a), tok.decode)
            c = critic(tok, tr.op.ids, score, claim)
            route = routing(claim, c["label"], past["dk"] is not None)
            chats = {"baseline": row["teacher"]}
            if past["dk"] is not None:
                chats["dk_old"] = past["dk"]
            if claim["positive"]:
                chats["notice"] = add_notice(row["teacher"], claim)
            if claim["eligible"]:
                chats["generic"] = add_notice(row["teacher"], claim, True)
            assert set(route.values()) == set(chats)
            assert past["teacher"] == tr.op.ids(tok, row["teacher"])
            values = {
                k: evaluate(score, tr.op.ids(tok, m), s, claim, loc)
                for k, m in chats.items()
            }
            if i == 0:
                again = evaluate(score, past["teacher"], s, claim, loc)
                assert again == values["baseline"]
            tr.append(
                out / "probes.jsonl",
                dict(
                    id=row["id"],
                    i=i,
                    claim=claim,
                    slot=loc,
                    tokens=s,
                    prompt=past["prompt"],
                    critic=c,
                    route=route,
                    variants=values,
                ),
            )
            if (i + 1) % 4 == 0:
                print("paired", i + 1, flush=True)
    finally:
        net.set_adapter("default")
