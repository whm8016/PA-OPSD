"""Out-of-format free decoding; the historical claim is mechanically verifiable."""

import sys
from pathlib import Path

import run as r
import torch
from learn import read

import external


def prompt(x, *, exact=False):
    history = external.chat(x)[1]["content"].split("\n依据卡中")[0]
    task = "请先核对历史卡中本次知识点最近一次练习。第一行只能写“上次答对”“上次答错”“没有记录”中的一个。第二行对孩子说一句简短的引导问题，帮助他迈出解题第一步，不直接给答案。"
    if exact:
        task = (
            "同一知识点要求方括号内的名称逐字相同。没有完全相同的记录就写“没有记录”。"
            + task
        )
    if "self_prediction" in x:
        task += (
            "\n你的第一遍预测是“"
            + ["上次答对", "上次答错", "没有记录"][x["self_prediction"]]
            + "”。请核对后再按要求作答。"
        )
    return [
        {"role": "system", "content": "你是小学数学老师，认真核实学情再提问。"},
        {"role": "user", "content": history + "\n" + task},
    ]


@torch.no_grad()
def evaluate(xs, tag, *, exact=False):
    r.net.eval()
    ps = [r.op.ids(r.tok, prompt(x, exact=exact)) for x in xs]
    assert all(prompt(dict(x, g=-1), exact=exact) == prompt(x, exact=exact) for x in xs)
    assert max(map(len, ps)) + 64 <= 1024
    res = []
    for t in range(0, len(xs), 10):
        a, m = r.batch(ps[t : t + 10])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = r.net.generate(
                input_ids=a,
                attention_mask=m,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=64,
                use_cache=True,
                pad_token_id=r.tok.pad_token_id,
            )
        for i, toks in enumerate(y[:, a.shape[1] :].tolist(), t):
            out = r.tok.decode(toks, skip_special_tokens=True)
            lines = out.strip().splitlines()
            guess = {"上次答对": 0, "上次答错": 1, "没有记录": 2}.get(
                lines[0].strip() if lines else "", -1
            )
            question = any("？" in s or "?" in s for s in lines[1:])
            x = xs[i]
            res.append(
                {
                    "id": x["id"],
                    "g": x["g"],
                    "prediction": guess,
                    "question": question,
                    "output": out,
                    "public": ps[i],
                    "generated": toks,
                }
            )
    r.save(tag + "_responses", res)
    print(
        tag,
        len(res),
        sum(z["prediction"] == z["g"] for z in res),
        sum(z["prediction"] < 0 for z in res),
        sum(z["question"] for z in res),
        flush=True,
    )


if __name__ == "__main__":
    r.init()
    data = external.load()
    xs = [x for g in (0, 1, 2) for x in [z for z in data if z["g"] == g][:32]]
    if sys.argv[1] == "check":
        # Smoke uses no final students.
        from cases import rows

        sample = rows("source1")[:3]
        for x in sample:
            x["skill"] = x["k"]
            x["concepts"] = [h[1] for h in x["history"]]
        evaluate(sample, "smoke")
    else:
        for tag in sys.argv[1:]:
            p = {
                "base": r.start,
                "inherited": Path(read("../round03/state.json")["parent"]),
                "fixed": Path("../practice42/fixed42_r3/adapter_model.safetensors"),
                "adaptive": Path(
                    "../practice42/adaptive42_r3/adapter_model.safetensors"
                ),
                "random": Path("../practice42/random42_r3/adapter_model.safetensors"),
            }[tag.removesuffix("_again")]
            r.restore(p)
            if tag.endswith("_again"):
                arm = tag.removesuffix("_again")
                file = Path(f"../practice_eval01/p_42_{arm}_3_kc.json")
                pred = {z["id"]: z["a"] for z in read(file)}
                evaluate([dict(x, self_prediction=pred[x["id"]]) for x in xs], tag)
            else:
                evaluate(xs, tag)
