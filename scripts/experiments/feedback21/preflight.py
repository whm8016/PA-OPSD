"""Use only historical B1 trajectories, archived code.zip and synthetic adapter checks."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch

from ..tutor_harness20.design import tokenizer
from ..tutor_loss20 import R as OLD
from . import live, verify

BASE = OLD / "b1_fit01"
ROOT = OLD.parent / "feedback21_20261220_r1"


def archived(path, name):
    payload = (BASE / "payload/code.zip").read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e"
    ):
        raise ValueError("Unrecognized B1 source bundle")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        parsed = ast.parse(z.read("scripts/experiments/study_cards/" + path + ".py"))
        fn = next(
            f for f in parsed.body if isinstance(f, ast.FunctionDef) and f.name == name
        )
    env = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), env)  # noqa: S102 - pinned source above
    return env[name]


class HistoryLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(-0.3, 0.3, 31))

    def forward(self, input_ids, logits_to_keep, use_cache):
        assert not use_cache and input_ids.shape[0] == 1
        series = input_ids.cumsum(-1)[0, -logits_to_keep:]
        return SimpleNamespace(logits=(self.w[None, :] * series[:, None]).unsqueeze(0))


def gradient_check():
    logits = archived("content_opsd", "logits")
    div = archived("content_opsd", "divergence")
    net = HistoryLogits()
    p, s = [1, 2, 3], [3, 4, 1, 9, 8]
    y = logits(net, p, s)
    assert torch.allclose(
        y[:, 0] / net.w[0], torch.tensor([6.0, 9.0, 13.0, 14.0, 23.0])
    )
    # Changing the token about to be predicted cannot alter that position.
    for i in range(len(s)):
        other = s[:i] + [s[i] + 1] + s[i + 1 :]
        changed = logits(net, p, other)
        assert torch.equal(y[: i + 1], changed[: i + 1])
        if i + 1 < len(s):
            assert not torch.equal(y[i + 1], changed[i + 1])
    results = []
    for cut in (0, 2, 4):
        net.zero_grad(set_to_none=True)
        y = logits(net, p, s)
        with torch.no_grad():
            t = logits(net, [2, 1, 5], s)
        st = {"number": 1, "checks": [], "suffix_checks": []}
        y.retain_grad()
        live.check_grad(y, t, cut, st)
        loss = live.suffix_loss(div, y, t, cut)
        if cut == 0:
            assert torch.equal(loss, div(y, t, "forward_kl"))
        (0.125 * loss).backward()
        assert torch.count_nonzero(y.grad[:cut]) == 0 and net.w.grad.norm().item() > 0
        assert not t.requires_grad
        results.append(
            {
                "cut": cut,
                "n": len(s) - cut,
                "relative": st["checks"][0],
                "grad": net.w.grad.norm().item(),
            }
        )
    return results


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    tok = tokenizer()
    fit = verify.rows(BASE / "payload/fit.jsonl")
    rolls = verify.rows(BASE / "result/rollouts.jsonl")
    dev = verify.rows(BASE / "payload/dev.jsonl")
    panel = Path(
        "outputs/pa_opsd/pedagogical_planning/structure128_20261220_r1/data01/panel.json"
    )
    assert len(fit) == 128 and len(dev) == 140
    assert [x["id"] for x in fit] == json.loads(panel.read_text("utf8"))["fit"]
    stops = [151645, 151643]
    stats = []
    for x, r in zip(fit, rolls, strict=True):
        assert x["id"] == r["id"]
        p, t = live.ids(tok, x["public"]), live.ids(tok, x["teacher"])
        assert r["prompt"] == p and r["teacher"] == t
        assert "学情记录" in x["public"][-1]["content"]
        assert x["teacher"][-1]["content"].startswith(x["public"][-1]["content"])
        d = r["tokens"]
        reply = live.plain(tok, d)
        assert reply == r["response"]
        rev = live.review_input(tok, x, live.paragraphs(tok, live.body(d, stops)))
        # Synthetic challenge for maximum available continuation budget, unrelated to factual quality.
        first = tok.encode("先看算式。接着验算。", add_special_tokens=False).ids + [
            151645
        ]
        feedback = tok.encode(
            "1|先看算式|这一步应当减去剩下的数量", add_special_tokens=False
        ).ids + [151645]
        packets = [
            live.prepare(tok, x, first, feedback, stops, k)
            for k in ("sdpo", "critic", "rewrite_control")
        ]
        assert all(
            z["route"] == z["method"] and z["base_teacher"] == t for z in packets
        )
        assert packets[1]["cut"] == packets[2]["cut"] > 0 and not packets[0]["cut"]
        assert all(z["teacher"] != t for z in packets)
        stats.append(
            {
                "id": x["id"],
                "public": len(p) + 192,
                "ce": len(p) + len(r["gold"]),
                "teacher": len(t) + 192,
                "review": len(rev) + 128,
                "demo_teacher": max(len(z["teacher"]) + 192 for z in packets),
                "demo_rewrite": max(
                    len(z["rewrite_prompt"]) + 192 - z["cut"] for z in packets
                ),
            }
        )
    maxima = {k: max(s[k] for s in stats) for k in stats[0] if k != "id"}
    maxima["dev"] = max(len(live.ids(tok, x["public"])) + 192 for x in dev)
    assert max(maxima.values()) < 32768
    sources = [
        panel,
        BASE / "payload/fit.jsonl",
        BASE / "payload/code.zip",
        BASE / "result/rollouts.jsonl",
        BASE / "payload/dev.jsonl",
        *Path(__file__).parent.glob("*.py"),
    ]
    cfg = {
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "fit": 128,
        "dev": 140,
        "api": 0,
        "gpu": 0,
        "simulated": True,
        "matched_all_b1": True,
        "maximum": maxima,
        "gradient": gradient_check(),
    }
    (folder / "rows.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in stats), "utf8"
    )
    (folder / "verified.json").write_text(json.dumps(cfg, indent=2), "utf8")
    print(maxima, cfg["gradient"])


if __name__ == "__main__":
    suffix = sys.argv[1]
    assert suffix.isdecimal()
    run(ROOT / ("preflight" + suffix))
