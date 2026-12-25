"""GPU payload for the fixed 420 SFT snapshot. Synthetic common prefix only."""

import json
import os

ARMS = ("public", "joint", "generic", "lesson")
BRANCH = "对错过"
CHOICE = [32664, 28726, 38182]


def validate(tok, tr, item, task):
    assert item["id"] == task["id"] and set(item) == {"id", "chats"}
    assert set(task) == {"id", "prompts", "items"} and list(item["chats"]) == list(
        task["prompts"]
    ) == list(ARMS)
    for arm, chat in item["chats"].items():
        assert tr.op.ids(tok, chat) == task["prompts"][arm]
    assert len(task["prompts"]["lesson"]) == len(task["prompts"]["generic"])
    seen = set()
    for k in task["items"]:
        assert set(k) == {"old", "text", "prefix", "options"}
        assert k["old"].isdigit() and k["old"] not in seen
        seen.add(k["old"])
        assert k["text"] == f"小同学，[{k['old']}]这道题你之前答"
        assert k["options"] == CHOICE and k["prefix"][-1] == 99590
        for ch, option in zip(BRANCH, CHOICE, strict=True):
            assert tok.encode(k["text"] + ch + "。", add_special_tokens=False) == k[
                "prefix"
            ] + [option, 1773]


def run(net, tok, tr, fit, replay, out):
    import torch

    assert len(fit) == len(replay) in (4, 128)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8") == ":4096:8"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    net.eval()
    net.set_adapter("snapshot")
    net.requires_grad_(False)
    assert not net.training and not any(x.requires_grad for x in net.parameters())
    assert net.active_adapter == "snapshot"
    try:
        with (
            torch.no_grad(),
            (out / "forward.jsonl").open("x", encoding="utf8") as stream,
        ):
            for i, (x, y) in enumerate(zip(fit, replay, strict=True)):
                validate(tok, tr, x, y)
                for k in y["items"]:
                    record = dict(
                        i=i,
                        id=x["id"],
                        old=k["old"],
                        prefix=k["prefix"],
                        options=k["options"],
                        values={},
                    )
                    for arm, p in y["prompts"].items():
                        seq = p + k["prefix"]
                        assert len(seq) < 32768
                        # tr.op.logits consumes prompt + response[:-1]. The one-token
                        # placeholder is never sent. The row at '答' scores all three branches.
                        z = tr.op.logits(net, seq, [CHOICE[0]])
                        assert tuple(z.shape) == (1, 152064) and not z.requires_grad
                        v = z[0].float()
                        top = v.topk(5)
                        raw = torch.cat(
                            [v[CHOICE], v.logsumexp(0).reshape(1), top.values]
                        ).tolist()
                        record["values"][arm] = dict(
                            raw=raw[:3],
                            log_z=raw[3],
                            top=top.indices.tolist(),
                            top_raw=raw[4:],
                            last_input=len(seq) - 1,
                        )
                    print(json.dumps(record, allow_nan=False), file=stream)
                if (i + 1) % 4 == 0:
                    stream.flush()
                    print("verified prefix", i + 1, flush=True)
    finally:
        net.set_adapter("default")
