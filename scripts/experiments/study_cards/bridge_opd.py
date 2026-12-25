"""History-grounded Content distillation with sampled public prefixes."""

import argparse
import csv
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch

from scripts.experiments.diagnoser_evidence.evidence import fields

from . import content_opsd as op
from .content_compare import CONTENT_LIMIT, generate, packet_rows
from .history_teacher import TRAIN, select

data = op.data
DEV = "49f71a9be049c7c2ca789c0c3ddc17c47199ab50cdf0a9bcfebd760c7c42b76d"


def view(row, note=None, reviewed=None):
    system, user = row["public"]
    current, card = user["content"].removeprefix("当前题\n").split("\n学情记录\n")
    hist = json.loads(card.split("\n预测诊断：")[0])["可引用历史"]
    cur = fields(current)
    candidates = []
    for h in hist:
        past = fields(h)
        if not past["date"] < cur["date"]:
            raise ValueError("Invalid history time")
        if past["qid"] != cur["qid"] and past["result"] == "正确":
            common = set(past["concepts"]) & set(cur["concepts"])
            candidates.append((len(common), past["date"], past["qid"]))
    target = max(candidates)[-1] if candidates else None
    candidate = target
    target = None
    hint = ""
    if reviewed is not None:
        if reviewed["past"] != candidate or reviewed["qid"] != cur["qid"] or note:
            raise ValueError("Review mismatch")
        if reviewed["bridge"] != "-":
            target = candidate
            hint = "数学联系：" + reviewed["bridge"]
    if note is not None:
        hint = select(hist, current, note)
        target = None if note["past"] == "-" else note["past"]
    guide = (
        "你是一位亲切的小学数学老师。用三句简短的中文，最多100字。不谈诊断和备课。"
        "结合给定的数学切入点，让孩子自己完成计算，最后只提一个具体问题。"
    )
    if target:
        guide += f"先从孩子之前做对的[{target}]题过渡，描述旧题的具体内容，指出数学上的共同点或关键差别。不要猜孩子的解法。请用‘还记得你之前做对的’开头，接上真实旧题的情境，不写编号。"
    else:
        guide += "没有可用的成功例子，直接从这道题开始，绝不提过去。"
    extra = (
        "\n教师备课（不照抄）\n数学切入点："
        + row["private"]
        + "\n"
        + hint
        + "\n"
        + guide
    )
    return [system, dict(user, content=user["content"] + extra)], target


def prepare(packet, source, links, review, out):
    import numpy as np

    from .classifier_content import features, unpack

    data.verify(source)
    if (
        data.digest(packet / "train.jsonl") != TRAIN
        or data.digest(packet / "dev.jsonl") != DEV
    ):
        raise ValueError("Wrong split")
    src = [
        r
        for f in ("sft_memory_first.jsonl", "stage2.jsonl")
        for r in data.read_jsonl(source / f)
    ]
    valid = data.read_jsonl(source / data.DEV_PROMPTS)
    overlap = data.overlaps(src, valid)
    if any(overlap.values()):
        raise ValueError("Split overlap")
    raw = {r["sample_id"]: r for r in src + valid}
    train = packet_rows(packet, "train")
    dev = packet_rows(packet, "dev")
    if [r["id"] for r in train + dev] != [r["sample_id"] for r in src + valid]:
        raise ValueError("Order")
    with links.open(encoding="utf8") as f:
        notes = {int(x["row"]): x for x in csv.DictReader(f, delimiter="\t")}
    with review.open(encoding="utf8") as f:
        reviews = {int(x["row"]): x for x in csv.DictReader(f, delimiter="\t")}
    if len(reviews) != 96 or len(notes) != 24:
        raise ValueError("Wrong review count")
    pos, neg, manual = [], [], []
    ties = []
    for i, row in enumerate(train + dev):
        cur, hist = unpack(raw[row["id"]])
        if any(fields(h)["date"] == fields(cur)["date"] for h in hist):
            ties.append(i)
        _, card, _ = features(cur, hist, (np.zeros(0), np.zeros(0)))
        if op.messages(cur, dict(row, card=card)) != row["public"]:
            raise ValueError("Cannot reconstruct input")
        if i >= len(train):
            if set(row) != {"id", "prediction", "public"}:
                raise ValueError("Development contains extra fields")
            continue
        teacher, target = view(row, notes.get(i), reviews.get(i))
        possible = any(
            fields(h)["result"] == "正确" and fields(h)["qid"] != fields(cur)["qid"]
            for h in card["可引用历史"]
        )
        (manual if i in notes else pos if possible else neg).append(
            {
                "id": row["id"],
                "public": row["public"],
                "teacher": teacher,
                "target": target,
                "index": i,
            }
        )
    rng = random.Random(42)
    rng.shuffle(pos)
    rng.shuffle(neg)
    rows = manual + neg[:8] + pos[:96]
    if {r["index"] for r in pos[:96]} != set(reviews):
        raise ValueError("Review panel")
    rng.shuffle(rows)
    if len(rows) != 128 or len({r["id"] for r in rows}) != 128:
        raise ValueError("Panel")
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "panel.jsonl", rows)
    data.write_json(
        out / "audit.json",
        {
            "overlap": overlap,
            "notes": data.digest(links),
            "review": data.digest(review),
            "train": TRAIN,
            "dev": DEV,
            "panel": data.digest(out / "panel.jsonl"),
            "ties": ties,
            "manual": len(manual),
            "none": sum(not r["target"] for r in rows),
        },
    )


def sample(model, tok, prompts, limit, fixed):
    width = max(map(len, prompts))
    x = torch.full(
        (len(prompts), width), tok.eos_token_id, device="cuda", dtype=torch.long
    )
    mask = torch.zeros_like(x)
    for i, p in enumerate(prompts):
        x[i, -len(p) :] = torch.tensor(p, device=x.device)
        mask[i, -len(p) :] = 1
    model.eval()
    with (
        torch.no_grad(),
        model.disable_adapter() if fixed else nullcontext(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        seq = model.generate(
            x,
            attention_mask=mask,
            max_new_tokens=limit,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )
    model.train()
    stops = model.generation_config.eos_token_id
    stops = {stops} if isinstance(stops, int) else set(stops or [tok.eos_token_id])
    return [
        s[: next((i + 1 for i, t in enumerate(s) if t in stops), len(s))]
        for s in seq[:, width:].tolist()
    ]


def loss_fn(student, teacher, method):
    s = student.float().log_softmax(-1)
    t = teacher.detach().float().log_softmax(-1)
    if method == "reverse":
        s, t = t, s
    loss = (t.exp() * (t - s)).sum(-1)
    w = torch.ones_like(loss)
    w[:8] = 3
    return (w * loss).sum() / w.sum()


def run(args):
    from transformers import AutoTokenizer

    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    audit = data.read_json(args.panel / "audit.json")
    if (
        data.digest(args.panel / "panel.jsonl") != audit["panel"]
        or data.digest(args.packet / "dev.jsonl") != DEV
    ):
        raise ValueError("Manifest")
    rows = data.read_jsonl(args.panel / "panel.jsonl")[: 4 if args.smoke else 128]
    dev = packet_rows(args.packet, "dev")
    records = {r["id"]: r for r in packet_rows(args.packet, "train")}
    if data.digest(args.packet / "train.jsonl") != TRAIN or any(
        r["public"] != records[r["id"]]["public"] or r["teacher"] == r["public"]
        for r in rows
    ):
        raise ValueError("Training mismatch")
    base = op.verified_base(args.pin, args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = op.baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    if any(v["frobenius"] for v in op.baseline.update_norms(model).values()):
        raise ValueError("Nonzero student at initialization")
    data.write_json(
        root / "config.json",
        {
            "ids": [r["id"] for r in rows],
            "audit": audit,
            "base": base["base_revision"],
            "lr": args.lr,
            "seed": args.seed,
            "init_seed": 42,
            "method": args.method,
            "rollout": args.tokens,
            "accum": 4,
            "code": data.digest(Path(__file__)),
        },
    )
    for i in range(0, len(rows), 4):
        batch = rows[i : i + 4]
        opt.zero_grad()
        prompts = [op.ids(tok, r["public"]) for r in batch]
        teachers = [op.ids(tok, r["teacher"]) for r in batch]
        if max(map(len, prompts + teachers)) + args.tokens > 32768:
            raise ValueError("Overflow")
        torch.manual_seed(args.seed + i)
        seqs = sample(model, tok, prompts, args.tokens, args.method == "fixed")
        for j, (p, t, s) in enumerate(zip(prompts, teachers, seqs, strict=True)):
            with torch.no_grad(), model.disable_adapter():
                y = op.logits(model, t, s)
            x = op.logits(model, p, s)
            loss = loss_fn(x, y, args.method)
            if j == 0:
                before = y.detach().cpu()
                student = x.detach().cpu()
                x.retain_grad()
            (loss / len(batch)).backward()
            if j == 0:
                direct = x.grad.float().norm(dim=-1).tolist()
                if not torch.isfinite(x.grad).all() or max(direct) <= 0:
                    raise ValueError("Missing direct gradient")
            with (root / "rollouts.jsonl").open("a", encoding="utf8") as f:
                print(
                    json.dumps(
                        {
                            "id": batch[j]["id"],
                            "tokens": s,
                            "prompt": p,
                            "teacher": t,
                            "response": tok.decode(s),
                            "loss": loss.item(),
                        },
                        ensure_ascii=False,
                    ),
                    file=f,
                )
            del loss, x, y
        grad = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
        opt.step()
        with torch.no_grad():
            with model.disable_adapter():
                if not torch.equal(
                    before, op.logits(model, teachers[0], seqs[0]).cpu()
                ):
                    raise ValueError("Teacher changed")
            delta = (
                (student.float() - op.logits(model, prompts[0], seqs[0]).cpu().float())
                .norm()
                .item()
            )
        if not grad > 0 or not delta > 0:
            raise ValueError("No student update")
        with (root / "steps.jsonl").open("a", encoding="utf8") as f:
            print(
                json.dumps(
                    {
                        "step": i // 4 + 1,
                        "teacher_equal": True,
                        "grad": grad,
                        "logit_delta": delta,
                        "direct_grad": direct,
                        "tokens": sum(map(len, seqs)),
                    }
                ),
                file=f,
            )
        print(i // 4 + 1, grad, delta, flush=True)
    norms = op.baseline.update_norms(model)
    if not any(v["frobenius"] for v in norms.values()):
        raise ValueError("Zero update")
    model.eval()
    model.save_pretrained(root / "adapter")
    with torch.no_grad():
        a = op.logits(model, prompts[0], seqs[0])
        model.load_adapter(root / "adapter", adapter_name="test")
        model.set_adapter("test")
        model.eval()
        if not torch.equal(a, op.logits(model, prompts[0], seqs[0])):
            raise ValueError("Reload")
    data.write_json(
        root / "receipt.json", {"steps": len(rows) // 4, "norms": norms, "reload": True}
    )
    cfg = {
        "base_revision": base["base_revision"],
        "manifest": data.digest(args.packet / "manifest.json"),
        "arm": args.method,
        "phase": "short" if args.smoke else "extended",
        "greedy": True,
        "max_new_tokens": CONTENT_LIMIT,
        "batch_size": 4,
        "adapter_sha256": data.digest(root / "adapter/adapter_model.safetensors"),
    }
    (root / "generate").mkdir()
    data.write_json(root / "generate/config.json", cfg)
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
        (root / "generate/responses.jsonl").open("x", encoding="utf8") as f,
    ):
        for k in range(0, 4 if args.smoke else len(dev), 4):
            group = dev[k : k + 4]
            pp = [op.ids(tok, r["public"]) for r in group]
            seq = generate(model, pp, tok)
            for r, p, s in zip(group, pp, seq, strict=True):
                print(
                    json.dumps(
                        {
                            "id": r["id"],
                            "prediction": r["prediction"],
                            "prompt": p,
                            "tokens": s,
                            "content": tok.decode(s, skip_special_tokens=True),
                        },
                        ensure_ascii=False,
                    ),
                    file=f,
                )
            f.flush()
            print("dev", k + len(group), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("packet", "panel", "pin", "model", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument(
        "--method", choices=["online", "fixed", "reverse"], default="online"
    )
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    run(ap.parse_args())
