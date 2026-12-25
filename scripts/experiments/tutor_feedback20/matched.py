"""Exact historical DK drafts, with the same review messages for the 7B snapshot."""

import json
from pathlib import Path

import torch

try:
    from . import probe as frozen
    from .core import digest, inspect_claim, placement
    from .qualify import additional_views, qualify, review_prompt
except ImportError:  # Hash-pinned GPU payload.
    import frozen
    from core import digest, inspect_claim, placement
    from qualify import additional_views, qualify, review_prompt


def lines(name):
    return [json.loads(s) for s in Path(name).read_text("utf8").splitlines()]


def stopped(net, tok, s):
    ids = net.generation_config.eos_token_id
    eos = {ids} if isinstance(ids, int) else set(ids or [tok.eos_token_id])
    assert not eos.intersection(s[:-1]) and (len(s) == 192 or s[-1] in eos)
    return s[-1] in eos


@torch.no_grad()
def run(net, tok, tr, fit, replay, out):
    assert len(fit) == len(replay) in (4, 128)
    n = len(fit)
    jobs = json.loads(Path("open_jobs.json").read_text("utf8"))[:n]
    draft = lines("draft.jsonl")[:n]
    dk = lines("dk_used.jsonl")[:n]
    for row, old, x, r, j in zip(fit, draft, replay, dk, jobs, strict=True):
        assert old["id"] == row["id"] == x["id"] == r["id"]
        assert old["tokens"] == x["tokens"] and old["prompt"] == x["prompt"]
        assert tok.decode(old["tokens"], skip_special_tokens=True) == old["content"]
        assert "\n教学稿：\n" + old["content"] + "\n" in j[1]["content"]
        if r["text"]:
            assert x["dk"] == review_prompt(row["teacher"], r["text"])
        else:
            assert x["dk"] is None
    net.eval()
    net.set_adapter("snapshot")
    net.requires_grad_(False)

    def score(p, s):
        return tr.op.logits(net, p, s)

    try:
        for i in range(0, n, 12):
            group = jobs[i : i + 12]
            prompts = [tr.op.ids(tok, m) for m in group]
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
            ):
                replies = tr.generate(net, prompts, tok)
            for k, (p, z) in enumerate(zip(prompts, replies, strict=True), start=i):
                assert 0 < len(z) <= 192
                reason = "stop" if stopped(net, tok, z) else "length"
                review = tok.decode(z[:-1] if reason == "stop" else z).strip()
                kind = qualify(review, draft[k]["content"], reason)
                row = fit[k]
                extra = additional_views(
                    row, dk[k]["text"], review if kind == "used" else ""
                )
                seq = replay[k]["tokens"]
                claim = inspect_claim(row, tok.decode(seq))
                loc = placement(
                    claim,
                    tok.decode(seq),
                    seq,
                    lambda s: frozen.encode(tok, s),
                    tok.decode,
                )
                values = {
                    name: frozen.evaluate(score, tr.op.ids(tok, chat), seq, claim, loc)
                    for name, chat in extra.items()
                }
                tr.append(
                    out / "reviews.jsonl",
                    dict(
                        id=row["id"],
                        i=k,
                        draft_sha=digest(seq),
                        prompt=p,
                        tokens=z,
                        text=review,
                        finish=reason,
                        kind=kind,
                        values=values,
                        slot=loc,
                    ),
                )
            print("open reviews", i + len(group), flush=True)
    finally:
        net.set_adapter("default")
    # No training or generated revision; the unmodified paired engine uses the same prefix.
    frozen.run(net, tok, tr, fit, replay, out)
