"""Pointwise evidence selection: propose Y/N and recheck both possible drafts."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

from . import bridge_opd as b
from .content_opsd import ids


def split(r):
    c, h = r["public"][1]["content"][4:].split("\n学情记录\n")
    h = json.loads(h.split("\n预测诊断")[0])["可引用历史"]
    assert all(time(x) < time(c) for x in h)
    return c, {qid(x): x for x in h if qid(x) != qid(c) and x.endswith("正确")}


def qid(s):
    return s.splitlines()[0].strip("[]")


def time(s):
    return s.rsplit("时间: ", 1)[1].splitlines()[0]


def stem(x):
    return x.split("\n知识点:")[0].split("\n", 1)[1]


def message(c, x, label=None):
    u = f"当前错题\n{stem(c)}\n已做对的旧题\n{stem(x)}\n能否用旧题引导当前题？必须能指出共同的具体数学关系、关键差别或可迁移的解题步骤。仅背景或大类相似不算。能选Y，不能选N。"
    if label is not None:
        u += "\n教师专用审阅结论（已核实，按此判断）：" + (
            "可类比，正确选择为Y。" if label else "不宜引用，正确选择为N。"
        )
    return [
        {
            "role": "system",
            "content": "你负责小学数学教学备课。给出初判，再独立复核初判是否正确。",
        },
        {"role": "user", "content": u},
    ]


def cases(train, dev):
    rows = []
    for r in train:
        c, h = split(r)
        if not h:
            continue
        if r["target"]:
            key = r["target"]
        else:
            cs = set(c.split("知识点: ")[1].splitlines()[0].split(", "))
            key = max(
                h,
                key=lambda k: (
                    len(
                        cs & set(h[k].split("知识点: ")[1].splitlines()[0].split(", "))
                    ),
                    time(h[k]),
                    k,
                ),
            )
        rows.append((r["id"], c, h[key], int(bool(r["target"]))))
    random.Random(42).shuffle(rows)
    tests = {}
    for r in dev:
        c, h = split(r)
        for k, x in h.items():
            name = f"[{qid(c)}]-[{k}]"
            if name in tests:
                assert message(c, x) == message(*tests[name])
            tests[name] = (c, x)
    assert len(rows) == 116 and len(tests) == 173
    return rows, tests


def save(name, obj):
    (root / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf8"
    )


def add(name, obj):
    with (root / name).open("a", encoding="utf8") as f:
        print(json.dumps(obj, ensure_ascii=False), file=f)


def prefix(c, x, label=None):
    return ids(tok, message(c, x, label)) + tok.encode(
        "初判：", add_special_tokens=False
    )


def verify(p, j):
    return p + [alphabet[j]] + suffix


def logits(seqs):
    w = max(map(len, seqs))
    assert w < 4096
    x = torch.full((len(seqs), w), tok.eos_token_id, device="cuda", dtype=torch.long)
    m = torch.zeros_like(x)
    for i, p in enumerate(seqs):
        x[i, -len(p) :] = torch.tensor(p, device=x.device)
        m[i, -len(p) :] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l = model(
            input_ids=x,
            attention_mask=m,
            position_ids=(m.cumsum(-1) - 1).clamp_min(0),
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, 0, :]
    return l[:, alphabet].float()


def eval_pairs(tests, name):
    model.eval()
    pairs = list(tests.items())[: 4 if args.smoke else None]
    with torch.no_grad():
        for start in range(0, len(pairs), 4):
            group = pairs[start : start + 4]
            ps = [prefix(c, x) for _, (c, x) in group]
            l = logits([v for p in ps for v in [p, verify(p, 0), verify(p, 1)]])
            for (key, _), p, probs in zip(
                group, ps, l.softmax(-1)[:, 1].reshape(-1, 3).tolist()
            ):
                a, n, y = probs
                add(
                    name + ".jsonl",
                    {
                        "pair": key,
                        "first": a,
                        "approve_n": n,
                        "approve_y": y,
                        "score": (1 - a) * (1 - n) + a * y,
                        "prompt": p,
                    },
                )
    print("predictions", name, len(pairs), flush=True)


def run():
    tr = b.data.read_jsonl(Path("panel/panel.jsonl"))
    assert (
        b.data.digest(Path("panel/panel.jsonl"))
        == "b95c4ed43d49a922f30d9949389e8e589002b2b32ca44a3a5a86a8eb203f831d"
    )
    assert b.data.digest(Path("packet/dev.jsonl")) == b.DEV
    train, tests = cases(tr, b.packet_rows(Path("packet"), "dev"))
    base = b.op.verified_base(Path("pin"), args.model)
    global tok, model, alphabet, suffix
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    alphabet = [tok.encode(j, add_special_tokens=False)[0] for j in "NY"]
    assert [tok.decode([i]) for i in alphabet] == list("NY")
    suffix = tok.encode(
        "\n复核：同意初判选Y，推翻初判选N。我的复核结果是：", add_special_tokens=False
    )
    torch.manual_seed(42)
    model = b.op.baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    assert not any(v["frobenius"] for v in b.op.baseline.update_norms(model).values())
    if args.smoke:
        train = train[:4]
    save(
        "config.json",
        {
            "base": base["base_revision"],
            "method": args.method,
            "feedback": args.feedback,
            "code": b.data.digest(Path(__file__)),
            "ids": [t[0] for t in train],
            "seed": args.seed,
            "alphabet": alphabet,
            "suffix": suffix,
            "lr": 5e-5,
        },
    )
    if (args.method == "online" and args.feedback == "mixed") or args.smoke:
        eval_pairs(tests, "base")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    model.train()
    for i in range(0, len(train), 4):
        group = train[i : i + 4]
        ps = [prefix(c, x) for _, c, x, g in group]
        ts = [prefix(c, x, g) for _, c, x, g in group]
        gold = torch.tensor([t[3] for t in group], device="cuda")
        with torch.no_grad():
            with model.disable_adapter():
                base_logits = logits(ps)
                anchor = logits(ts)
            probs = (logits(ps) if args.method == "online" else base_logits).softmax(-1)
            torch.manual_seed(args.seed + i)
            draft = (
                torch.multinomial(probs, 1).view(-1) if args.method != "sft" else gold
            )
            a = draft.tolist()
            v = [verify(p, j) for p, j in zip(ps, a)]
            tv = [verify(t, j) for t, j in zip(ts, a)]
            with model.disable_adapter():
                teacher = logits(tv)
        opt.zero_grad()
        first = logits(ps)
        first.retain_grad()
        loss1 = torch.nn.functional.cross_entropy(first, gold)
        (loss1 * 0.5).backward()
        check = logits(v)
        check.retain_grad()
        agree = gold.eq(draft).long()
        hard = torch.nn.functional.one_hot(agree, 2).float()
        if args.method == "sft" or args.feedback == "hard":
            target = hard
        elif args.feedback == "aligned":
            # Translate the teacher's label distribution into a verdict on this draft.
            # A proposed N is accepted iff the correct label is N.
            label_probs = anchor.softmax(-1)
            mapped = torch.where(
                draft[:, None].bool(), label_probs, label_probs.flip(1)
            )
            target = torch.where((mapped.argmax(-1) == agree)[:, None], mapped, hard)
        else:
            target = 0.8 * hard + 0.2 * teacher.softmax(-1)
        assert torch.equal(target.argmax(-1), agree)
        loss2 = torch.nn.functional.kl_div(
            check.log_softmax(-1), target, reduction="batchmean"
        )
        (loss2 * 0.5).backward()
        g = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
        opt.step()
        with torch.no_grad():
            with model.disable_adapter():
                assert torch.equal(anchor, logits(ts)) and torch.equal(
                    teacher, logits(tv)
                )
            delta = (first.detach() - logits(ps)).norm().item()
        direct = [x.grad.norm().item() for x in [first, check]]
        assert g > 0 and delta > 0 and min(direct) > 0
        add(
            "steps.jsonl",
            {
                "step": i // 4 + 1,
                "grad": g,
                "delta": delta,
                "direct": direct,
                "teacher_same": True,
                "ce": loss1.item(),
                "kl": loss2.item(),
                "gold": gold.tolist(),
                "draft": a,
                "agree": agree.tolist(),
                "target": target.tolist(),
                "teacher": teacher.tolist(),
                "teacher_first": anchor.tolist(),
                "policy": probs.tolist(),
                "student": first.tolist(),
                "verify": check.tolist(),
                "prompts": ps,
                "privileged": ts,
            },
        )
        print(i // 4 + 1, round(g, 3), round(delta, 3), a, agree.tolist(), flush=True)
    model.eval()
    model.save_pretrained(root / "adapter")
    norms = b.op.baseline.update_norms(model)
    assert any(v["frobenius"] for v in norms.values())
    with torch.no_grad():
        x = logits(ps)
        model.load_adapter(root / "adapter", adapter_name="reloaded")
        model.set_adapter("reloaded")
        model.eval()
        assert torch.equal(x, logits(ps))
    save(
        "receipt.json",
        {
            "steps": len(train) // 4,
            "norms": norms,
            "reload": True,
            "sha": b.data.digest(root / "adapter/adapter_model.safetensors"),
        },
    )
    eval_pairs(tests, "student")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path)
    p.add_argument("--method", choices=["online", "fixed", "sft"])
    p.add_argument("--feedback", choices=["mixed", "hard", "aligned"], default="mixed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root = args.out
    root.mkdir()
    run()
