"""Bridge two-token strategy distillation with frozen FLAN and a trainable output adapter."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def prepare(out):
    from scripts.experiments.tutoring_screen.run import load

    train, dev, _, files = load("bridge")
    raw = {}
    for file in files[1:]:
        for n, row in enumerate(json.loads(file.read_text(encoding="utf8"))):
            raw[f"{file.stem}/{n}/{row['c_id']}"] = row
    labels = list(run_path(str(files[0]))["STRATEGIES_N2V"])
    records = []
    for fold, entries in [("train", train), ("dev", dev)]:
        for key, group, _, _, gold in entries:
            r = raw[key]
            split = fold
            if fold == "train":
                split = (
                    "continue"
                    if int(digest(group.encode())[:8], 16) % 3 == 0
                    else "anchor"
                )
            dialogue = "\n".join(t["user"] + ": " + t["text"] for t in r["c_h"])
            records.append(
                {
                    "id": key,
                    "group": group,
                    "split": split,
                    "public": r["lesson_topic"] + "\n" + dialogue,
                    "private": " ".join(t["text"] for t in r["c_r_"]),
                    "gold": labels.index(gold),
                }
            )
    partitions = [
        {r["group"] for r in records if r["split"] == k}
        for k in ("anchor", "continue", "dev")
    ]
    assert all(not a & b for i, a in enumerate(partitions) for b in partitions[i + 1 :])
    save(
        out,
        {
            "sources": {str(p): digest(p.read_bytes()) for p in files},
            "labels": labels,
            "rows": records,
        },
    )


def cache_states(model_dir, payload):
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers.modeling_outputs import BaseModelOutput

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    letters = "ABCDEFGHIJK"
    ids = [tok.encode(c, add_special_tokens=False) for c in letters]
    assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == 11
    codes = torch.tensor(ids).flatten()
    menu = ", ".join(
        c + "=" + s.replace("_", " ")
        for c, s in zip(letters, payload["labels"], strict=True)
    )
    end = (
        "\nChoose the tutor strategy. Output two letters: tentative, then final. "
        + menu
    )
    final_ids = tok.encode(end)
    states, logits = [], []
    for view in ["public", "private"]:
        hs, ls = [], []
        for r in payload["rows"]:
            # Identical public context budget; preserve the most recent turns.
            public = tok.encode(r["public"], add_special_tokens=False)[-256:]
            private = (
                tok.encode("\nExpert reply: " + r["private"], add_special_tokens=False)[
                    :128
                ]
                if view == "private"
                else []
            )
            inputs = torch.tensor([public + private + final_ids])
            with torch.inference_mode():
                encoded = model.encoder(input_ids=inputs).last_hidden_state
                decoder = torch.stack(
                    [
                        torch.full_like(codes, model.config.decoder_start_token_id),
                        codes,
                    ],
                    dim=1,
                )
                result = model(
                    decoder_input_ids=decoder,
                    encoder_outputs=BaseModelOutput(
                        last_hidden_state=encoded.expand(len(codes), -1, -1)
                    ),
                    use_cache=False,
                    output_hidden_states=True,
                )
                hidden = result.decoder_hidden_states[-1]
                h = torch.cat([hidden[:1, 0], hidden[:, 1]])
                scores = result.logits.index_select(-1, codes)
                ls.append(torch.cat([scores[:1, 0], scores[:, 1]]))
                hs.append(normalize(h))
        states.append(torch.stack(hs))
        logits.append(torch.stack(ls))
    return torch.stack(states), torch.stack(logits)


def run(args):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(4)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    save(out / "status.json", {"status": "running"})
    payload = json.loads(args.data.read_text(encoding="utf8"))
    source = json.loads((args.model / "source.json").read_text())
    for name, expected in source["files"].items():
        assert digest((args.model / name).read_bytes()) == expected
    save(
        out / "config.json",
        {
            "source": source,
            "input_hash": digest(args.data.read_bytes()),
            "seeds": [31, 32, 33],
            "epochs": [12, 3],
            "batch": 16,
            "lr": 0.015,
            "public_tokens": 256,
            "private_tokens": 128,
        },
    )
    h, base = cache_states(args.model, payload)
    torch.save({"hidden": h, "base_logits": base}, out / "frozen_states.pt")
    rows = payload["rows"]
    y = torch.tensor([r["gold"] for r in rows])
    anchor, cont, dev = [
        torch.tensor([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ("anchor", "continue", "dev")
    ]
    print("Frozen states ready", len(anchor), len(cont), len(dev), flush=True)

    def score(w, view, batch, pos):
        return base[view, batch, pos] + h[view, batch, pos] @ w

    def sample(scores, u):
        return (
            (scores.detach().softmax(-1).cumsum(-1) < u[:, None]).sum(-1).clamp_max(10)
        )

    def evaluate(w, view):
        draft = score(w, 0, dev, 0).argmax(1)
        return score(w, view, dev, draft + 1).argmax(1)

    def whash(w):
        return digest(w.detach().numpy().tobytes())

    with (
        (out / "steps.jsonl").open("x") as log,
        (out / "predictions.jsonl").open("x") as predictions,
    ):
        for seed in [31, 32, 33]:
            gen = torch.Generator().manual_seed(seed)
            w = torch.zeros((h.shape[-1], 11), requires_grad=True)
            opt = torch.optim.Adam([w], lr=0.015)
            for _ in range(12):
                for batch in anchor[torch.randperm(len(anchor), generator=gen)].split(
                    16
                ):
                    draft = sample(
                        score(w, 0, batch, 0), torch.rand(len(batch), generator=gen)
                    )
                    loss = (
                        sum(
                            F.cross_entropy(score(w, v, batch, p), y[batch])
                            for v in [0, 1]
                            for p in [0, draft + 1]
                        )
                        / 4
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            teacher = w.detach().clone()
            before = whash(teacher)
            torch.save(teacher, out / f"{seed}_anchor.pt")
            results = {
                "anchor": evaluate(teacher, 0),
                "privileged_teacher": evaluate(teacher, 1),
            }
            batches = [
                (batch, torch.rand(len(batch), generator=gen))
                for _ in range(3)
                for batch in cont[torch.randperm(len(cont), generator=gen)].split(16)
            ]
            for mode in ["gold_ce", "fixed_kl", "online_kl"]:
                w = teacher.clone().requires_grad_()
                opt = torch.optim.Adam([w], lr=0.015)
                for step, (b, u) in enumerate(batches):
                    draft = sample(
                        score(teacher if mode == "fixed_kl" else w, 0, b, 0), u
                    )
                    s = score(w, 0, b, draft + 1)
                    target = score(teacher, 1, b, draft + 1).softmax(-1)
                    loss = (
                        F.cross_entropy(s, y[b])
                        if mode == "gold_ce"
                        else F.kl_div(s.log_softmax(-1), target, reduction="batchmean")
                    )
                    opt.zero_grad()
                    loss.backward()
                    grad = w.grad.norm().item()
                    opt.step()
                    print(
                        json.dumps(
                            {
                                "seed": seed,
                                "mode": mode,
                                "step": step,
                                "ids": [rows[i]["id"] for i in b],
                                "draft": draft.tolist(),
                                "loss": loss.item(),
                                "gradient": grad,
                            }
                        ),
                        file=log,
                    )
                assert whash(teacher) == before and whash(w) != before
                results[mode] = evaluate(w.detach(), 0)
                torch.save(w.detach(), out / f"{seed}_{mode}.pt")
            for j, i in enumerate(dev):
                print(
                    json.dumps(
                        {
                            "seed": seed,
                            "id": rows[i]["id"],
                            "group": rows[i]["group"],
                            "gold": int(y[i]),
                            "pred": {k: int(v[j]) for k, v in results.items()},
                        }
                    ),
                    file=predictions,
                )
    save(
        out / "status.json",
        {
            "status": "complete",
            "judge_calls": 0,
            "device": "cpu",
            "frozen_backbone": True,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.prepare:
        a.prepare.parent.mkdir(parents=True, exist_ok=True)
        prepare(a.prepare)
    else:
        run(a)
