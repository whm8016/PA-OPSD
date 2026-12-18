import sys, time, random
from pathlib import Path
import numpy as np
import torch
from scripts.experiments.tutor_loop import engine as e
from scripts.experiments.tutor_loop.train import restore, audit, weightpath
from .task import contrast, prompt

parent = e.home / "runs/tutor_loop_20261215_r1/cycle01/result/r1_skill"


def tokens(x, blind=False):
    return e.ids(prompt(x, blind))


def forward(ps):
    w = max(map(len, ps))
    assert w < 768
    a = torch.full((len(ps), w), e.tok.pad_token_id, device="cuda", dtype=torch.long)
    m = torch.zeros_like(a)
    for j, p in enumerate(ps):
        a[j, -len(p) :] = torch.tensor(p, device="cuda")
        m[j, -len(p) :] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = (
            e.net(
                input_ids=a,
                attention_mask=m,
                position_ids=(m.cumsum(-1) - 1).clamp_min(0),
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
    z = y[:, labels]
    return z[:, 1] - z[:, 0], y.argmax(-1), z.logsumexp(-1) - y.logsumexp(-1)


@torch.no_grad()
def evaluate(xs, name, blind=False, bs=40):
    e.net.eval()
    ps = [tokens(x, blind) for x in xs]
    assert all(
        prompt(x, blind)
        == prompt(
            {**x, "uid": "none", "id": "none", "op": "leak", "key": "leak"}, blind
        )
        for x in xs
    )
    unique = sorted(set(map(tuple, ps)), key=lambda p: (len(p), p))
    results = {}
    for i in range(0, len(unique), bs):
        a = unique[i : i + bs]
        z, y, m = forward(a)
        results.update(zip(a, zip(z.tolist(), y.tolist(), m.exp().tolist())))
    arr = [
        dict(
            id=x.get("id", str(j)),
            logit=results[tuple(p)][0],
            raw=results[tuple(p)][1],
            mass=results[tuple(p)][2],
            tokens=p,
        )
        for j, (p, x) in enumerate(zip(ps, xs, strict=True))
    ]
    e.save(name, arr)
    print(
        name,
        len(arr),
        len(unique),
        round(np.mean([x["mass"] for x in arr]), 3),
        time.ctime(),
        flush=True,
    )
    return np.asarray([x["logit"] for x in arr])


def init():
    global labels
    e.init(sys.argv[1])
    assert (
        e.sha(weightpath(parent))
        == "04054627b12a65242ebe3bd06e50a7ef2134dcadafcb7a0e053733176a825d44"
    )
    restore(parent, True)
    audit(parent, True)
    labels = [e.tok.encode(v, add_special_tokens=False)[0] for v in ("错", "对")]
    assert [e.tok.decode(s) for s in labels] == ["错", "对"]
    e.save(
        "binding",
        dict(
            parent=e.sha(weightpath(parent)),
            labels=labels,
            code={p.name: e.sha(p) for p in Path(__file__).parent.glob("*.py")},
        ),
    )


def challenge(rows):
    return [z for x in rows for z in contrast(x, x["alts"][0])]


def probe():
    xs = challenge(e.pool("probe"))
    for blind in [False, True]:
        s = evaluate(xs, "masked" if blind else "visible", blind).reshape(-1, 4)
        print(((s > 0) == [1, 1, 0, 0]).sum(0))
    gen = e.gen([tokens(x) for x in xs[:8]], 5)
    e.save("raw", [e.tok.decode(y) for y in gen])
    e.save("receipt", dict(updates=0))


if __name__ == "__main__":
    init()
    if sys.argv[2].startswith("probe"):
        probe()
    else:
        from .training import main

        main(sys.modules[__name__], sys.argv[2])
