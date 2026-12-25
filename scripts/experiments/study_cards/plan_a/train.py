"""Plan A. No remote launcher, no scoring API, no implicit training mode."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .. import bridge_opd as bridge
from .. import content_opsd as op
from ..content_compare import CONTENT_LIMIT, generate
from . import reward
from .prepare import PACKET_SHA, check, data

PIN = "5ac64a2b238078cb9d07fc72cb5bf1db26be3c2e5820c472c9d72f1d57355971"
ARMS = ("sft", "vanilla", "grpo", "epi420", "epi", "fixed")
MATCHED = ("sft420", "neutral420")
MATCHED_PIN = "38621e9b2813a16ad89723948519c979c69026e6417cfff6aabdc37022da0736"


def load(root, arm):
    check(arm in ARMS + MATCHED, "arm")
    hashes = data.read_json(root / "manifest.json")["hashes"]
    if arm in MATCHED:
        check(
            data.digest(root / "manifest.json") == MATCHED_PIN, "Matched panel changed"
        )
    else:
        check(
            hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            == PIN,
            "Panel hashes changed",
        )

    def get(name, n):
        p = root / (name + ".jsonl")
        check(data.digest(p) == hashes[name], name)
        rows = data.read_jsonl(p)
        check(len(rows) == len({r["id"] for r in rows}) == n, name)
        return rows

    if arm == "epi420" or arm in MATCHED:
        rows = get(arm, 420)
    else:
        rows = get("public128", 128)
        aux = get("epi" if arm == "fixed" else arm, 128)
        for row, extra in zip(rows, aux, strict=True):
            check(row["id"] == extra["id"] and set(row) & set(extra) == {"id"}, "join")
            row.update(extra)
    if arm == "grpo":
        for row, label in zip(rows, get("sft", 128), strict=True):
            check(row["id"] == label["id"], "reference mismatch")
            row["reference"] = label["content"]
    dev = get("dev", 140)
    check(not {r["id"] for r in rows} & {r["id"] for r in dev}, "dev overlap")
    return rows, dev


def tokens_for(tok, row):
    p = op.ids(tok, row["public"])
    if "content" in row:
        s = tok.encode(row["content"], add_special_tokens=False) + [tok.eos_token_id]
        check(len(p) + len(s) <= 32768 and len(s) > 1, "SFT length")
        return p, s
    if "teacher" in row:
        t = op.ids(tok, row["teacher"])
        check(p != t and max(len(p), len(t)) + 64 <= 32768, "teacher")
        return p, t
    check(len(p) + reward.LIMIT <= 32768, "GRPO length")
    return p, None


def append(path, row):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def loss_for(x, ref, record, arm):
    if arm in ("sft", "sft420"):
        y = torch.tensor(record["tokens"], device=x.device)
        return torch.nn.functional.cross_entropy(x.float(), y)
    if arm == "grpo":
        loss, stats = reward.objective(
            x, ref, record["tokens"], record["old_logp"], record["advantage"]
        )
        record.update(stats)
        return loss
    return bridge.loss_fn(x, ref, "forward")


@torch.no_grad()
def frozen(model, p, s):
    model.eval()
    if "snapshot" in model.peft_config:
        from .warm import reference
        return reference(model, p, s)
    with model.disable_adapter():
        return op.logits(model, p, s)


def step(model, tok, batch, arm, opt, params, out, number, probe):
    opt.zero_grad(set_to_none=True)
    paired = [tokens_for(tok, r) for r in batch]
    prompts = [p for p, _ in paired]
    groups = []
    if arm == "grpo":
        groups = [
            reward.sample_group(model, tok, p, r)
            for r, p in zip(batch, prompts, strict=True)
        ]
    else:
        seqs = (
            [t for _, t in paired]
            if arm in ("sft", "sft420")
            else bridge.sample(model, tok, prompts, 64, arm == "fixed")
        )
        groups = [[{"tokens": s, "response": tok.decode(s)}] for s in seqs]
    anchor = None
    total = 0
    active = 0
    for row, (p, t), group in zip(batch, paired, groups, strict=True):
        supervise = arm != "grpo" or any(r["advantage"] != 0 for r in group)
        active += int(supervise)
        teacher = t if "teacher" in row else p
        for k, record in enumerate(group):
            s = record["tokens"]
            total += len(s)
            record.update(id=row["id"], prompt=p, candidate=k)
            if "teacher" in row:
                record.update(teacher=t)
            if arm == "grpo":
                record.update(math_step=row["math_step"])
            if not probe and supervise and record.get("in_loss", True):
                ref = frozen(model, teacher, s)
                model.train()
                x = op.logits(model, p, s)
                check(
                    x.requires_grad and not ref.requires_grad and len(s) == len(x),
                    "gradient path",
                )
                loss = loss_for(x, ref, record, arm)
                record.update(loss=loss.item())
                inspect = anchor is None and (arm != "grpo" or record["advantage"] != 0)
                if inspect:
                    x.retain_grad()
                (
                    loss / (len(batch) * sum(v.get("in_loss", True) for v in group))
                ).backward()
                if inspect:
                    g = x.grad.float().norm(dim=-1)
                    check(torch.isfinite(g).all() and g.max() > 0, "direct gradient")
                    anchor = (teacher, p, s, ref.cpu(), x.detach().cpu(), g.tolist())
                del loss, x, ref
            append(out / "rollouts.jsonl", record)
    stats = {
        "batch": number,
        "active_groups": active,
        "tokens": total,
        "updated": False,
    }
    if not probe and anchor is not None:
        teacher, p, s, before, student, direct = anchor
        norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
        check(norm > 0, "zero gradient")
        opt.step()
        with torch.no_grad():
            check(torch.equal(before, frozen(model, teacher, s).cpu()), "base drift")
            model.train()
            delta = (
                (student.float() - op.logits(model, p, s).cpu().float()).norm().item()
            )
            check(0 < delta < float("inf"), "no update")
        stats.update(
            grad=norm,
            logit_delta=delta,
            direct_grad=direct,
            updated=True,
            base_equal=True,
        )
    append(out / "steps.jsonl", stats)
    return stats["updated"]


@torch.inference_mode()
def export(model, tok, dev, out, config):
    dest = out / "generate"
    dest.mkdir()
    data.write_json(
        dest / "config.json",
        {
            "base_revision": config["base"],
            "manifest": PACKET_SHA,
            "arm": config["arm"],
            "phase": "short" if len(dev) == 4 else "extended",
            "greedy": True,
            "max_new_tokens": CONTENT_LIMIT,
            "batch_size": 4,
            "adapter_sha256": data.digest(out / "adapter/adapter_model.safetensors"),
        },
    )
    model.eval()
    for i in range(0, len(dev), 4):
        rows = dev[i : i + 4]
        prompts = [op.ids(tok, r["public"]) for r in rows]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seqs = generate(model, prompts, tok)
        for row, p, s in zip(rows, prompts, seqs, strict=True):
            append(
                dest / "responses.jsonl",
                {
                    "id": row["id"],
                    "prediction": row["prediction"],
                    "prompt": p,
                    "tokens": s,
                    "content": tok.decode(s, skip_special_tokens=True),
                },
            )


def validate_mode(args, config):
    if args.mode == "probe":
        check(args.arm == "grpo", "probe only for GRPO")
        return
    previous = (
        "smoke" if args.mode == "formal" else ("probe" if args.arm == "grpo" else None)
    )
    if previous:
        check(args.previous is not None, "Missing " + previous + " evidence")
        receipt = data.read_json(args.previous / "receipt.json")
        last = data.read_json(args.previous / "config.json")
        check(
            all(last[k] == v for k, v in config.items()) and last["mode"] == previous,
            "different settings",
        )
        if previous == "smoke":
            check(
                receipt["updates"] == 1
                and receipt["reload"]
                and receipt["responses"] == 4,
                "bad smoke",
            )
        else:
            check(
                receipt["updates"] == 0
                and receipt["candidates"] == 16
                and args.reward_reviewed,
                "Review actual candidate rankings before GRPO smoke",
            )


def probe_review(out, rows):
    records = data.read_jsonl(out / "rollouts.jsonl")
    blind = [
        "# 训练集候选回复盲审",
        "先看学情卡与回复，独立选择最有帮助的一条并记录硬伤，之后再打开分项文件。",
    ]
    ranking = []
    for row in rows:
        group = [r for r in records if r["id"] == row["id"]]
        check(
            [r["candidate"] for r in group] == list(range(reward.GROUP)),
            "group incomplete",
        )
        blind.extend(
            [
                "## " + row["id"],
                row["public"][1]["content"],
                "供审核的数学切入点\n\n" + row["math_step"],
            ]
        )
        for r in group:
            blind.extend(
                ["### 候选 " + str(r["candidate"] + 1), r["response"] or "（空）"]
            )
        ranking.append(
            {
                "id": row["id"],
                "ranked": [
                    {
                        "number": r["candidate"] + 1,
                        **{
                            k: r[k]
                            for k in (
                                "reward",
                                "probs",
                                "reason",
                                "rating_mass",
                                "advantage",
                            )
                            if k in r
                        },
                    }
                    for r in sorted(group, key=lambda r: -r["reward"])
                ],
            }
        )
    (out / "blind.md").write_text("\n\n".join(blind), encoding="utf8")
    data.write_json(out / "ranking.json", ranking)
    return len(records)


def run(args):
    from transformers import AutoTokenizer

    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

    rows, dev = load(args.inputs, args.arm)
    probe = args.mode == "probe"
    lr = 5e-6 if args.arm == "grpo" else 5e-5
    config = {
        "arm": args.arm,
        "seed": args.seed,
        "init_seed": 42,
        "lr": lr,
        "batch": 4,
        "pin": MATCHED_PIN if args.arm in MATCHED else PIN,
        "code": {
            Path(m.__file__).name: data.digest(Path(m.__file__))
            for m in (bridge, op, reward, op.baseline)
        },
        "entry": data.digest(Path(__file__)),
        "base": "a09a35458c702b33eeacc393d103063234e8bc28",
    }
    if getattr(args, "parent", None):
        from . import warm
        check(args.arm in MATCHED, "stage two requires the matched panel")
        config.update(parent=warm.validate(args.parent), warm_entry=data.digest(Path(warm.__file__)))
    if args.arm == "grpo":
        config.update(
            beta=reward.BETA,
            clip=reward.CLIP,
            group=reward.GROUP,
            limit=reward.LIMIT,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            std_floor=reward.FLOOR,
            rubric=reward.AXES,
        )
    elif args.arm not in ("sft", "sft420"):
        config.update(rollout=64, temperature=0.8, top_p=0.95, weights=[3, 1], first=8)
    validate_mode(args, config)
    if args.mode != "formal":
        # Include three affected examples in the intervention smoke test.
        rows = (
            [rows[i] for i in (0, 5, 10, 13)] if args.arm == "neutral420" and "parent" not in config else rows[:4]
        )
        dev = dev[:4]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    data.write_json(
        out / "config.json",
        dict(
            config,
            mode=args.mode,
            ids=[r["id"] for r in rows],
            dev=[r["id"] for r in dev] if not probe else [],
            previous=str(args.previous),
        ),
    )
    check(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "Requires BF16 CUDA",
    )
    check(
        op.verified_base(args.pin, args.model)["base_revision"] == config["base"],
        "base",
    )
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = op.baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    if "parent" in config:
        warm.initialize(model, args.parent)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    params = [p for p in model.parameters() if p.requires_grad]
    if "parent" in config:
        warm.audit(model, args.parent, initial=True)
    else:
        check(params and not any(v["frobenius"] for v in op.baseline.update_norms(model).values()), "init")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    updates = 0
    for i in range(0, len(rows), 4):
        torch.manual_seed(args.seed + i)
        updates += int(
            step(
                model,
                tok,
                rows[i : i + 4],
                args.arm,
                opt,
                params,
                out,
                i // 4 + 1,
                probe,
            )
        )
        print(i + 4, updates, flush=True)
    if probe:
        data.write_json(
            out / "receipt.json",
            {"updates": 0, "candidates": probe_review(out, rows)},
        )
        return
    norms = (warm.audit(model, args.parent, initial=False)
             if "parent" in config else op.baseline.update_norms(model))
    check(updates and any(v["frobenius"] for v in norms.values()), "no updates")
    model.eval()
    model.save_pretrained(out / "adapter", selected_adapters=["default"])
    with torch.no_grad():
        p = op.ids(tok, rows[0]["public"])
        s = data.read_jsonl(out / "rollouts.jsonl")[0]["tokens"]
        before = op.logits(model, p, s)
        model.load_adapter(out / "adapter", adapter_name="test")
        model.set_adapter("test")
        model.eval()
        check(torch.equal(before, op.logits(model, p, s)), "reload")
    export(model, tok, dev, out, config)
    results = data.read_jsonl(out / "generate/responses.jsonl")
    check([r["id"] for r in results] == [r["id"] for r in dev], "dev coverage")
    data.write_json(
        out / "receipt.json",
        {
            "updates": updates,
            "reload": True,
            "norms": norms,
            "responses": len(results),
            "empty": sum(not r["content"].strip() for r in results),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "model", "pin", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS + MATCHED, required=True)
    parser.add_argument("--mode", choices=("probe", "smoke", "formal"), required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--reward-reviewed", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
