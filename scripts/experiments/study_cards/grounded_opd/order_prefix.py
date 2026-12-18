"""Frozen prefix probe. No generation, no private input and no updates."""

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from scripts.experiments.study_cards.grounded_opd.consistency import js
from scripts.experiments.study_cards.grounded_opd.order import swap
from scripts.experiments.study_cards.grounded_opd.order_augment import digit_positions
from scripts.experiments.study_cards.plan_a.train import check, data, op


def score(model, prefix, continuation, verify):
    logits = op.logits(model, prefix, continuation)
    check(
        not logits.requires_grad and len(logits) == len(continuation),
        "frozen causal shape",
    )
    target = torch.tensor(continuation, device=logits.device)
    logp = logits.float().log_softmax(-1).gather(1, target[:, None]).flatten()
    delta = []
    if verify:
        for j, v in enumerate(continuation):
            single = (
                op.logits(model, prefix + continuation[:j], [v])[0]
                .float()
                .log_softmax(-1)[v]
            )
            delta.append(abs(float(single - logp[j])))
        check(max(delta) < 0.6, "causal alignment")
    return logp.tolist(), delta


@torch.inference_mode()
def run(mode):
    cfg = data.read_json(Path("probe_plan.json"))
    out = Path("prefix_" + mode)
    out.mkdir()
    source = Path("../matched420_bupt_20261215_r1/sft420/generate/responses.jsonl")
    dev = Path("inputs/dev.jsonl")
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    check(
        data.digest(source) == cfg["source"] and data.digest(dev) == cfg["dev"],
        "source",
    )
    check(data.digest(Path(__file__)) == cfg["entry"], "entry")
    check(
        op.verified_base(Path("pin"), base)["base_revision"] == cfg["base"], "revision"
    )
    check(cfg["updates"] == 0 and len(cfg["items"]) == 80, "probe size")
    if mode == "full":
        smoke = data.read_json(Path("prefix_smoke/receipt.json"))
        check(smoke["cfg"] == cfg and smoke["n"] == 4 * len(cfg["arms"]), "smoke")
    model = op.baseline.new_student(base)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    rows = data.read_jsonl(dev)
    anchor = data.read_jsonl(source)
    offsets = cfg["items"][:4] if mode == "smoke" else cfg["items"]
    n = 0
    with (out / "measurements.jsonl").open("x", encoding="utf8") as f:
        for arm, h in cfg["arms"].items():
            adapter = Path(arm) / "adapter"
            path = adapter / "adapter_model.safetensors"
            check(data.digest(path) == h, "adapter hash")
            model.load_adapter(str(adapter), adapter_name=arm, is_trainable=False)
            model.set_adapter(arm)
            model.requires_grad_(False)
            model.eval()
            check(
                model.active_adapter == arm
                and not any(p.requires_grad for p in model.parameters()),
                "frozen",
            )
            weights = load_file(str(path))
            for k, t in model.named_parameters():
                if "." + arm + "." in k:
                    check(
                        torch.equal(
                            t.cpu(), weights.pop(k.replace("." + arm + ".", "."))
                        ),
                        "weight",
                    )
            check(not weights, "complete adapter")
            for j, item in enumerate(offsets):
                i = item["index"]
                row, prior = rows[i], anchor[i]
                alt, edit = swap(row)
                check(
                    edit == item["edit"] and row["id"] == prior["id"] == item["id"],
                    "id",
                )
                a, b = [op.ids(tok, x["public"]) for x in [row, alt]]
                check(a == prior["prompt"] and len(a) == len(b) and a != b, "prompt")
                m = re.search(r"\[([0-9]+)\]", prior["content"])
                current = row["public"][1]["content"].splitlines()[1][1:-1]
                pos = digit_positions(tok, prior["tokens"], current)
                check(m and m[1] != current and pos[0] == item["cut"], "digit")
                pre = prior["tokens"][: pos[0]]
                check(tok.decode(pre) == prior["content"][: m.start(1)], "prefix")
                digits = prior["tokens"][pos[0] : pos[0] + len(m[1])]
                check(tok.decode(digits) == m[1], "digit range")
                ps = [a + pre, b + pre]
                orig, twin = [op.logits(model, p, digits) for p in ps]
                divergence = js(orig, twin, list(range(len(digits))))
                first = js(orig, twin, [0])
                check(torch.isfinite(divergence) and torch.isfinite(first), "finite")
                scores = []
                errors = []
                for p in ps:
                    pair = []
                    for k in ["success", "wrong"]:
                        s = tok.encode(edit[k] + "]", add_special_tokens=False)
                        check(tok.decode(s) == edit[k] + "]", "candidate")
                        logp, delta = score(model, p, s, j == 0)
                        pair.append(logp)
                        errors += delta
                    scores.append(pair)
                rec = {
                    "arm": arm,
                    "index": i,
                    "id": row["id"],
                    "prefix": pre,
                    "digits": digits,
                    "js": float(divergence),
                    "first": float(first),
                    "scores": scores,
                    "errors": errors,
                }
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
                n += 1
                if j % 10 == 0:
                    print(arm, j, flush=True)
    data.write_json(
        out / "receipt.json", {"cfg": cfg, "n": n, "updates": 0, "mode": mode}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "full"])
    run(ap.parse_args().mode)
