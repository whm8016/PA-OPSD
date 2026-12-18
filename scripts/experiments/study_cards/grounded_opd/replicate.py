"""Paired stage-two order replication and teacher/prefix interventions."""
import random
from . import run as original
import argparse
from pathlib import Path
import torch
from ..plan_a import train as tr, warm
from ..plan_a.train import op, bridge, check, data, append
from . import panel



ARMS = ('joint314', 'sft314', 'nodemo42', 'fixed42', 'joint2718', 'sft2718')


def prepare(rows, arm):
    check(arm in ARMS, "unregistered condition")
    seed = int(arm.lstrip("abcdefghijklmnopqrstuvwxyz"))
    if seed != 42:
        random.Random(seed).shuffle(rows)
    if arm == "nodemo42":
        for row in rows:
            msg = row["teacher"][1]
            head, middle = msg["content"].split("\n教学示范中可参考的片段（仅供备课）\n")
            _, end = middle.split("\n请按给定学情和指定策略写给学生。")
            msg["content"] = head + "\n请按给定学情和指定策略写给学生。" + end
    return seed


class SnapshotSampler:
    """Only the sampling forward uses the first-stage adapter on public prompts."""
    def __init__(self, model):
        self.model = model

    def __getattr__(self, key):
        return getattr(self.model, key)

    def __call__(self, *args, **kwargs):
        # The logits helper calls model(...); special methods bypass __getattr__.
        return self.model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        model = self.model
        check(model.active_adapter == "default", "sampling entry")
        try:
            model.set_adapter("snapshot")
            model.requires_grad_(False)
            model.eval()
            return model.generate(*args, **kwargs)
        finally:
            model.set_adapter("default")


def run(args):
    from transformers import AutoTokenizer
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

    gold, dev = tr.load(args.inputs, "sft420")
    notes, dev2 = tr.load(args.inputs, "neutral420")
    check(dev == dev2, "dev")
    rows = [panel.make(a, b) for a, b in zip(gold, notes, strict=True)]
    check(len(rows) == 420 and sum(bool(r["spans"]) for r in rows) == 202, "panel")
    seed = prepare(rows, args.arm)
    sft = args.arm.startswith("sft")
    if sft:
        rows = [{k: x[k] for k in ("public", "content", "id", "prediction")} for x in rows]
    cfg = dict(
        joint=data.digest(Path(original.__file__)),
        sampling="none" if sft else "snapshot" if args.arm == "fixed42" else "online",
        arm=args.arm,
        seed=seed,
        init_seed=42,
        lr=5e-5,
        batch=4,
        pin=tr.MATCHED_PIN,
        base="a09a35458c702b33eeacc393d103063234e8bc28",
        parent=warm.validate(args.parent),
        entry=data.digest(Path(__file__)),
        warm_entry=data.digest(Path(warm.__file__)),
        panel=data.digest(Path(panel.__file__)),
        prior=data.digest(Path(tr.__file__)),
        code={
            Path(m.__file__).name: data.digest(Path(m.__file__))
            for m in (bridge, op, op.baseline)
        },
        rollout=0 if sft else 192,
        temperature=0.8,
        top_p=0.95,
        weights=[3, 1],
        first=8,
        ce=1.0 if sft else 0.5,
    )
    tr.validate_mode(args, cfg)
    if args.mode == "smoke":
        rows, dev = rows[:4], dev[:4]
    out = args.out
    out.mkdir(exist_ok=False)
    data.write_json(
        out / "config.json",
        dict(
            cfg, mode=args.mode, ids=[x["id"] for x in rows], dev=[x["id"] for x in dev]
        ),
    )
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "device")
    check(
        op.verified_base(args.pin, args.model)["base_revision"] == cfg["base"], "base"
    )
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = op.baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    warm.initialize(model, args.parent)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    params = [p for p in model.parameters() if p.requires_grad]
    warm.audit(model, args.parent, initial=True)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
    for i in range(0, len(rows), 4):
        torch.manual_seed(cfg["seed"] + i)
        batch = rows[i : i + 4]
        if sft:
            tr.step(model, tok, batch, "sft420", opt, params, out, i // 4 + 1, False)
        else:
            active = SnapshotSampler(model) if args.arm == "fixed42" else model
            original.step(active, tok, batch, "uniform", opt, params, out, i // 4 + 1)
        print(i + 4, i // 4 + 1, flush=True)
    norms = warm.audit(model, args.parent, initial=False)
    model.eval()
    model.save_pretrained(out / "adapter", selected_adapters=["default"])
    with torch.no_grad():
        p = op.ids(tok, rows[0]["public"])
        seq = data.read_jsonl(out / "rollouts.jsonl")[0]["tokens"]
        before = op.logits(model, p, seq)
        model.load_adapter(out / "adapter", adapter_name="test")
        model.set_adapter("test")
        model.eval()
        check(torch.equal(before, op.logits(model, p, seq)), "reload")
    tr.export(model, tok, dev, out, cfg)
    pred = data.read_jsonl(out / "generate/responses.jsonl")
    check([r["id"] for r in pred] == [r["id"] for r in dev], "coverage")
    data.write_json(
        out / "receipt.json",
        dict(
            updates=len(rows) // 4,
            reload=True,
            norms=norms,
            responses=len(pred),
            empty=sum(not r["content"].strip() for r in pred),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("model", "parent", "inputs", "pin", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--mode", choices=["smoke", "formal"], required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    run(ap.parse_args())
