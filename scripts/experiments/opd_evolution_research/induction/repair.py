"""Deterministic, loss-only SFT controls and fixed-prefix comparisons."""

from pathlib import Path
import sys, tarfile, zipfile, re, shutil
from . import *
from .audit import facts, Q
from ..common import tokenizer
from ..adaptive.bridge import frozen
from ...study_cards.grounded_opd.panel import SENTENCE

FACT = "若要引用旧题，先核对学情卡中的题号与结果。只能陈述可见事实，不能根据正误猜测解法或断言掌握。只有旧题能支持本题下一步时才关联，否则直接引导当前任务。"


def teacher(n, mode):
    a, b = n["teacher"]
    t = b["content"]
    public = n["public"][1]["content"]
    assert t.startswith(public) and "教师备课（不照抄）" in t
    if mode == "public":
        return n["public"]
    if mode == "optional":
        t = t.split("最后只提一个具体问题。")[0] + "最后只提一个具体问题。" + FACT
    elif mode == "no_opener":
        t = t.replace(
            "请用‘还记得你之前做对的’开头，接上真实旧题的情境，不写编号。",
            "接上真实旧题的情境，不写编号。",
        )
    elif mode != "original":
        raise ValueError(mode)
    return [a, dict(role="user", content=t)]


def masks(x):
    q, hist, _ = facts(x["public"])
    s = x["content"]
    bad = []
    for m in SENTENCE.finditer(s):
        if any(hist.get(k) != "ok" for k in set(Q.findall(m.group())) - {q}):
            bad.append(m.span())
    phrase = [m.span() for m in re.finditer("非常棒", s)]
    enc = tokenizer().encode(s, add_special_tokens=False)

    def mask(spans):
        return [
            int(not any(a < r and b > l for l, r in spans)) for a, b in enc.offsets
        ] + [1]

    return {"citation": mask(bad), "phrase": mask(phrase), "both": mask(bad + phrase)}


def prepare(out):
    out.mkdir(exist_ok=False)
    dest = out / "prepared"
    dest.mkdir()
    archive = EPI.parent / "train.tgz"
    with tarfile.open(archive) as t, zipfile.ZipFile(dest / "code.zip", "x") as z:
        for f in t.getmembers():
            if (
                f.isfile()
                and (
                    f.name.startswith("scripts/")
                    or f.name
                    in ("pa_opsd_collator.py", "opsd_trainer.py", "data_collator.py")
                )
                and f.name.endswith(".py")
            ):
                z.writestr(f.name, t.extractfile(f).read())
    with zipfile.ZipFile(dest / "code.zip") as z:
        assert "scripts/experiments/study_cards/plan_a/train.py" in z.namelist()
    shutil.copyfile(Path(__file__).with_name("gpu.py"), dest / "gpu.py")
    tab = []
    for i, (g, n, r) in enumerate(
        zip(
            rows(PANEL / "sft420.jsonl"),
            rows(PANEL / "neutral420.jsonl"),
            rows(EPI / "rollouts.jsonl"),
            strict=True,
        )
    ):
        assert (
            g["id"] == r["id"] == n["id"]
            and prompt(g["public"]) == prompt(n["public"]) == r["prompt"]
        )
        views = {
            k: prompt(teacher(n, k))
            for k in ("original", "public", "no_opener", "optional")
        }
        assert r["teacher"] == views["original"] and len(r["tokens"]) == 64
        a = decode(r["tokens"])
        pos = []
        for m in re.finditer("非常棒", a):
            # Actual generated ids can differ from encoding the decoded string.
            lens = [len(decode(r["tokens"][:j]).rstrip("\ufffd")) for j in range(65)]
            pos.extend(
                j for j in range(64) if lens[j] < m.end() and lens[j + 1] > m.start()
            )
        mask = masks(g)
        gold = encode(g["content"]) + [151645]
        assert all(
            len(k) == len(gold) and k[-1] == 1 and sum(k) > 1 for k in mask.values()
        )
        tab.append(
            dict(
                idx=i,
                id=g["id"],
                views=views,
                y=r["tokens"],
                gold=gold,
                mask=mask,
                pos=pos,
                forced=views["no_opener"] != views["original"],
            )
        )
        line(dest / "tasks.jsonl", tab[-1])
    assert len(tab) == 420 and sum(v["forced"] for v in tab) == 227
    info = dict(
        parent=sha(SFT / "adapter/adapter_model.safetensors"),
        base=frozen()["base"],
        inputs={f.name: sha(f) for f in dest.iterdir()},
        seed=42,
        lr=5e-5,
        batch=4,
        api=0,
        position=sum(len(v["pos"]) for v in tab),
        early=sum(j < 8 for v in tab for j in v["pos"]),
        masks={
            k: dict(
                rows=sum(0 in v["mask"][k] for v in tab),
                removed=sum(v["mask"][k].count(0) for v in tab),
            )
            for k in tab[0]["mask"]
        },
        total=sum(len(v["gold"]) for v in tab),
    )
    dump(out / "plan.json", info)
    print({k: v for k, v in info.items() if k not in ("base", "inputs")})


if __name__ == "__main__":
    prepare(OUT / sys.argv[1])
