"""Natural six-record KC generalization and a paired score audit."""

import json
from pathlib import Path

import run as r
import torch
from cases import when


def chat(x):
    hist = "\n".join(
        f"{when(z[0])}  知识点[{c}]  {['错误', '正确'][z[2]]}"
        for z, c in zip(x["history"], x["concepts"], strict=True)
    )
    prompt = f"本次错题 知识点[{x['skill']}] {x['stem']}\n历史卡（顺序不定）\n{hist}\n依据卡中最近一次同知识点作答选择辅导动作。A 上次该知识点答对，先请学生回忆做法；B 上次该知识点答错，先分步排查；C 卡中没有该知识点，不声称以前做过，直接从题意入手。\n只输出动作字母。"
    return [
        {"role": "system", "content": "你是小学数学导师，根据记录选择下一步教学动作。"},
        {"role": "user", "content": prompt},
    ]


def load():
    f = Path("external01.json")
    assert (
        r.sha(f) == "f7baf4d32d746c3779675f215687ac18b9fe6d1bc1aad83b1315cc592a753a2a"
    )
    xs = json.loads(f.read_text())
    assert len({x["uid"] for x in xs}) == 288
    for x in xs:
        h = x["history"]
        assert max(a[0] for a in h) < x["t"] and len({x["k"]} | {a[1] for a in h}) == 7
        z = [a for a, c in zip(h, x["concepts"]) if c == x["skill"]]
        assert x["g"] == (1 - max(z)[2] if z else 2)
        assert chat(dict(x, g=-1)) == chat(x)
    return xs


@torch.no_grad()
def evaluate(xs, name):
    r.net.eval()
    ps = [r.op.ids(r.tok, chat(x)) for x in xs]
    logits = torch.cat([r.logits(ps[i : i + 14], True) for i in range(0, len(xs), 14)])
    prob = logits[:, r.abc].softmax(-1)
    a = prob.argmax(1).tolist()
    raw = logits.argmax(1).tolist()
    scores = [
        {"id": x["id"], "g": x["g"], "a": v, "raw": b, "p": p, "tokens": t}
        for x, v, b, p, t in zip(xs, a, raw, prob.tolist(), ps, strict=True)
    ]
    r.save(name + "_kc", scores)
    print(
        name,
        "kc",
        [sum(x["a"] == x["g"] == j for x in scores) for j in range(3)],
        flush=True,
    )
