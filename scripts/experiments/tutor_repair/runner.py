"""Fresh versus frozen student experience on paired, verified LongTutor histories."""

import sys, math, random, time
import torch, transformers, peft
from scripts.experiments.study_cards.plan_a import train as tr, warm
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
from scripts.experiments.study_cards import content_opsd as op
from task import *
import task

OLD = Path("../../grounded_opd_bupt_20261215_r1")
START = OLD / "uniform/adapter"
MODEL = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
WEIGHT = "d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0"
CONFIG = "16bbc533a256daa7ad47adf1afbb47a448d98f6ad16521edfb9a9a546d1fdb28"
BASE = "a09a35458c702b33eeacc393d103063234e8bc28"
SEED = 1216
D = Path("panel")
O = Path("result")
W = "adapter_model.safetensors"


def load():
    global net, tok
    assert (
        __debug__
        and digest(START / W) == WEIGHT
        and digest(START / "adapter_config.json") == CONFIG
    )
    assert op.verified_base(OLD / "pin", MODEL)["base_revision"] == BASE
    assert torch.cuda.is_bf16_supported()
    assert (
        digest(Path(tr.__file__))
        == "92b65d92614688563fc7904533b7ad3eb97a48284ed805766e015db52f5c7fca"
    )
    assert (
        digest(Path(warm.__file__))
        == "7ddb88bb4395e42a9d6f2bc1fd519ff7233dd8a3c453f067095a0c2d21f714b9"
    )
    assert (
        digest(Path(op.__file__))
        == "54296032c86c7c957e163a6441c6f2d1b4f7bd806c267afaa763860ace08f260"
    )
    m = read(D / "manifest.json")
    for f in D.glob("*.jsonl"):
        assert digest(f) == m["files"][f.name]
    O.mkdir()
    write(
        O / "config.json",
        dict(
            base=BASE,
            parent=WEIGHT,
            seed=SEED,
            stage=sys.argv[1],
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            tf=transformers.__version__,
            peft=peft.__version__,
            bf16=True,
            input=digest(D / "manifest.json"),
            plan=digest("plan.md"),
            code=[digest(__file__), digest(task.__file__)],
            lr=2e-5,
            batch=4,
            views=2,
            prefix=56,
            dev=192,
            weight_decay=0,
            clip=1,
        ),
    )
    torch.manual_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    net = op.baseline.new_student(MODEL)
    reduce_mlp_peak(net, training_only=True)
    warm.initialize(net, START)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    net.eval()
    audit(START, True)


@torch.no_grad()
def audit(path, initial=False):
    # Freeze a separate reference. It is used only for auditing actual parameter changes.
    assert net.active_adapter == "default"
    src = warm.weights(path)
    changes = []
    for n, p in net.named_parameters():
        update = ".default." in n and ".lora_" in n
        assert p.requires_grad == update, n
        if not update:
            assert p.grad is None
    for n, m in net.named_modules():
        if not hasattr(m, "lora_A") or "default" not in m.lora_A:
            continue
        assert m.scaling["default"] == m.scaling["snapshot"] == 2
        mats = []
        for k in ["lora_A", "lora_B"]:
            u = getattr(m, k)["default"].weight
            a = getattr(m, k)["snapshot"].weight
            assert a.data_ptr() != u.data_ptr() and torch.equal(
                a.cpu(), src.pop(f"{n}.{k}.weight")
            )
            if initial:
                assert torch.equal(u, a)
            mats.append((u.cpu(), a.cpu()))
        if not initial:
            (u, a), (v, b) = mats
            delta = warm.change(u, v, a, b, 2)
            assert math.isfinite(delta) and delta > 0
            changes.append(delta)
    assert not src and (initial or len(changes) == 196)
    return changes


def restore(path):
    state = warm.weights(path)
    for key in ["snapshot", "default"]:
        peft.set_peft_model_state_dict(net, state, adapter_name=key)
    net.set_adapter("default")
    net.eval()
    audit(path, True)


def pack(ps):
    w = max(map(len, ps))
    assert 0 < w and w + 192 <= 32768
    x = torch.full((len(ps), w), tok.eos_token_id, device="cuda", dtype=torch.long)
    mask = torch.zeros_like(x)
    for j, p in enumerate(ps):
        x[j, -len(p) :] = torch.tensor(p, device="cuda", dtype=torch.long)
        mask[j, -len(p) :] = 1
    return x, mask


@torch.no_grad()
def infer(data, name, limit=56, bs=16):
    net.eval()
    out = []
    for i in range(0, len(data), bs):
        group = data[i : i + bs]
        ps = [op.ids(tok, z["public"]) for z in group]
        x, mask = pack(ps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            batch = net.generate(
                x,
                attention_mask=mask,
                max_new_tokens=limit,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                use_cache=True,
            )
        stops = net.generation_config.eos_token_id
        stops = {stops} if isinstance(stops, int) else set(stops or [tok.eos_token_id])
        for r, p, s in zip(group, ps, batch[:, x.shape[1] :].tolist(), strict=True):
            s = s[: next((j + 1 for j, w in enumerate(s) if w in stops), len(s))]
            y = tok.decode(s, skip_special_tokens=True)
            result = dict(
                id=r["id"],
                prediction=r["prediction"],
                prompt=p,
                tokens=s,
                content=y,
                **status(r, y),
            )
            add(O / (name + ".jsonl"), result)
            out.append(result)
        print(name, len(out), len(data), time.time(), flush=True)
    return out


def prefix(r, a):
    """Position after the opening bracket of the first non-current citation, preserving own tokens."""
    cid = facts(r)[0]
    match = next((m for m in REF.finditer(a["content"]) if m[1] != cid), None)
    if not match:
        return None
    cut = a["content"][: match.start(1)]
    for j in range(1, len(a["tokens"]) + 1):
        if tok.decode(a["tokens"][:j], skip_special_tokens=True) == cut:
            return a["tokens"][:j]
    return None


def mine(pairs, generated, arm, k, count):
    pool = []
    for j, pair in enumerate(pairs):
        a, b = generated[2 * j : 2 * j + 2]
        assert a["id"] == b["id"] == pair[0]["id"] == pair[1]["id"]
        meta = rank(pair, [a["content"], b["content"]])
        if meta is None:
            continue
        pr = [prefix(r, z) for r, z in zip(pair, [a, b])]
        if not all(pr):
            continue
        pool.append(dict(idx=j, id=a["id"], prefixes=pr, **meta))
    rng = random.Random(SEED + k)
    rng.shuffle(pool)
    if arm != "random":
        pool.sort(key=lambda m: -m["priority"])
    write(O / f"{arm}{k}_pool.json", pool)
    assert len(pool) >= count, (len(pool), count)
    xs = []
    for row in pool[:count]:
        for view, r in enumerate(pairs[row["idx"]]):
            p = op.ids(tok, r["public"])
            assert p == generated[2 * row["idx"] + view]["prompt"]
            label = (
                row["target"]
                if arm != "rule"
                else next(
                    q(t)
                    for t in split(r if view == 0 else pairs[row["idx"]][0])[1][H]
                    if q(t) in facts(r)[1]
                )
            )
            y = tok.encode(label + "]", add_special_tokens=False)
            assert label in facts(r)[1] and tok.decode(y) == label + "]"
            xs.append(
                dict(
                    id=row["id"],
                    view=view,
                    prompt=p,
                    prefix=row["prefixes"][view],
                    label=label,
                    target=y,
                    priority=row["priority"],
                )
            )
    return xs


def forward(xs):
    ps = [x["prompt"] + x["prefix"] + x["target"][:-1] for x in xs]
    a, mask = pack(ps)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    n = max(len(x["target"]) for x in xs)
    gold = torch.full((len(xs), n), -100, device="cuda", dtype=torch.long)
    for j, x in enumerate(xs):
        gold[j, -len(x["target"]) :] = torch.tensor(x["target"], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = net(
            input_ids=a,
            attention_mask=mask,
            position_ids=pos,
            logits_to_keep=n,
            use_cache=False,
        ).logits.float()
    return z, gold


def update(tag, path, xs):
    restore(path)
    assert len(xs) % 8 == 0
    pars = [p for p in net.parameters() if p.requires_grad]
    assert len(pars) == 392
    opt = torch.optim.AdamW(pars, lr=2e-5, weight_decay=0.0)
    write(O / (tag + "_examples.json"), xs)
    result = []
    for j in range(0, len(xs), 8):
        group = xs[j : j + 8]
        net.train()
        opt.zero_grad(set_to_none=True)
        z, y = forward(group)
        keep = y.ne(-100)
        z.retain_grad()
        if j == 0:
            a = group[0]
            with torch.no_grad():
                ref = op.logits(net, a["prompt"] + a["prefix"], a["target"]).float()
                err = (z[0, -len(ref) :] - ref).abs().max().item()
                assert err < 2.5, err
                before = z.detach().cpu()
        ce = torch.nn.functional.cross_entropy(z.transpose(1, 2), y, reduction="none")
        loss = (ce.sum(1) / keep.sum(1)).mean()
        loss.backward()
        nz = z.grad.float().norm(dim=-1)
        assert torch.all(nz[~keep] == 0)
        # Check gradients on each supervised logit, including near-saturated tokens.
        a, b = torch.where(keep)
        c = y[a, b]
        grad = z.grad[a, b, c]
        prob = (-ce[keep]).exp()
        expected = (prob - 1) / (len(group) * keep.sum(1)[a])
        diff = (expected - grad).abs().max().item()
        assert diff < 1e-6 and torch.isfinite(nz).all() and nz.max().item() > 0
        norm = torch.nn.utils.clip_grad_norm_(pars, 1.0).item()
        assert math.isfinite(norm) and norm > 0
        opt.step()
        rec = dict(
            batch=j // 8,
            lr=opt.param_groups[0]["lr"],
            grad_norm=norm,
            loss=loss.item(),
            direct=nz.tolist(),
            targets=y.tolist(),
            single_max_delta=err if not j else None,
            target_grad=grad.tolist(),
            max_grad_diff=diff,
            ce=ce.detach().tolist(),
        )
        result.append(rec)
        add(O / (tag + "_steps.jsonl"), rec)
        print(tag, j // 8 + 1, rec["loss"], norm, flush=True)
        del z, ce, loss, prob, expected, grad
    net.eval()
    diffs = audit(path)
    dest = O / tag
    net.save_pretrained(dest, selected_adapters=["default"])
    with torch.no_grad():
        after = forward(xs[:8])[0].cpu()
        change = (after - before).norm().item()
        assert change > 0
        restore(dest)
        assert torch.equal(after, forward(xs[:8])[0].cpu())
    receipt = dict(
        parent=digest(path / W),
        sha=digest(dest / W),
        steps=len(result),
        updated=len(diffs),
        l2=math.sqrt(sum(x * x for x in diffs)),
        reload=True,
        logit_delta=change,
        snapshot_equal=True,
        tokens=sum(len(x["target"]) for x in xs),
        min_grad=min(x["grad_norm"] for x in result),
    )
    write(O / (tag + "_receipt.json"), receipt)
    return dest, receipt


def paired(vs):
    a, b = vs[::2], vs[1::2]
    return dict(
        both=sum(x["hit"] and y["hit"] for x, y in zip(a, b, strict=True)),
        A=sum(x["hit"] for x in a),
        T=sum(x["hit"] for x in b),
        outside=sum(x["outside"] or y["outside"] for x, y in zip(a, b, strict=True)),
    )


def check(parent, child):
    return (
        child["both"] >= parent["both"]
        and child["A"] >= parent["A"] - 1
        and child["outside"] <= parent["outside"] + 1
    )


def flat(v):
    return [r for p in v for r in p]


def smoke():
    pairs = rows(D / "smoke.jsonl")
    a = infer(flat(pairs), "source")
    xs = mine(pairs, a, "live", 0, 4)
    dest, rec = update("live0", START, xs)
    b = infer(flat(pairs), "reloaded")
    dev = rows(D / "dev.jsonl")[:4]
    y = infer([r["A"] for r in dev], "student", 192, 4)
    restore(START)
    start = infer([r["A"] for r in dev], "initial", 192, 4)
    prev = rows(OLD / "uniform/generate/responses.jsonl")[:4]
    for x, t in zip(start, prev, strict=True):
        assert all(x[k] == t[k] for k in ("id", "prompt", "tokens", "content")), x["id"]
    assert all(x["content"] for x in y)
    write(
        O / "done.json", dict(smoke=rec, before=paired(a), after=paired(b), reproduce=4)
    )


def train():
    assert read(Path("../smoke02/result/done.json"))["reproduce"] == 4
    arms = ["live", "fixed", "random", "rule"]
    paths = {a: START for a in arms}
    history = []
    for k in range(1, 4):
        learn = rows(D / f"learn{k}.jsonl")
        gate = rows(D / f"check{k}.jsonl")
        restore(START)
        frozen = infer(flat(learn), f"fixed{k}_source")
        if k > 1:
            restore(paths["live"])
            live = infer(flat(learn), f"live{k}_source")
        else:
            live = frozen
        previous = {}
        for arm in arms:
            tag = arm + str(k)
            par = paths[arm]
            sha = digest(par / W)
            xs = mine(learn, live if arm == "live" else frozen, arm, k, 24)
            if k == 1 and arm == "fixed":
                assert xs == read(O / "live1_examples.json")
                paths[arm] = paths["live"]
                history.append(dict(history[-1], arm=arm, reuse="live1"))
                add(O / "history.jsonl", history[-1])
                continue
            if sha not in previous:
                restore(par)
                previous[sha] = (tag, paired(infer(flat(gate), tag + "_before")))
            name, before = previous[sha]
            paths[arm], rec = update(tag, par, xs)
            after = paired(infer(flat(gate), tag + "_after"))
            event = dict(
                k=k,
                arm=arm,
                before=before,
                before_source=name,
                after=after,
                pass_gate=check(before, after),
                **rec,
            )
            add(O / "history.jsonl", event)
            history.append(event)
    write(O / "done.json", history)


def test():
    src = Path("../fit01/result")
    assert len(read(src / "done.json")) == 12
    dev = rows(D / "dev.jsonl")
    for name in ["start", "live", "fixed", "random", "rule"]:
        pat = START if name == "start" else src / (name + "3")
        restore(pat)
        write(O / (name + ".json"), dict(sha=digest(pat / W)))
        for v in "ATB":
            # Same 16-person batches and width across all weights, including the parent.
            infer([r[v] for r in dev], name + "_" + v, 192, 16)
    write(O / "done.json", dict(n=140, weights=5, views=3))


if __name__ == "__main__":
    load()
    {"smoke02": smoke, "fit01": train, "read01": test}[sys.argv[1]]()
