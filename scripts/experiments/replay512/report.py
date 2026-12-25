"""No network. Reconstruct paired comparisons and audit exact matches and missingness."""

import sys, html
from collections import Counter
from statistics import mean
from . import R, sha, read, rows, lines, dump
from .stage import prepare, bind, MODEL
from .score import count, D, CAP
from ..instructional_correctness.analyze import DIMS, paired, summary, parse
from ..dk_teacher128.grade import last

NAMES = dict(
    M1="同稿纯 CE", M2="开头加权", M2u="位置等权", demo="完整示范 CE", ce="首错纠正 CE"
)


def ledger():
    result = {}
    for k, files in [
        ("IC", list(D.glob("*/ic*/*.claim"))),
        ("Content", list(D.glob("*/official*/calls/*.claim"))),
    ]:
        stop = Counter()
        tokens = Counter()
        for f in files:
            cfg = read(f)
            assert cfg["model"] == MODEL
            raw = f.with_suffix(".json")
            if not raw.exists():
                stop["no_response"] += 1
                continue
            r = read(raw)
            assert r["model"] == MODEL
            stop[r["choices"][0]["finish_reason"]] += 1
            tokens.update({k: v for k, v in r["usage"].items() if type(v) == int})
        result[k] = dict(calls=len(files), finish=dict(stop), tokens=dict(tokens))
    assert count() == 983 + sum(v["calls"] for v in result.values()) <= CAP
    return dict(
        prior=983,
        total=count(),
        limit=CAP,
        additional=result,
        provider=read(D / "config.json"),
    )


def gather(arm, old, root):
    dest = D / arm
    src = root / ("result/" + arm + ".jsonl")
    assert (
        sha(src)
        == sha(dest / "responses.jsonl")
        == read(root / "returned.json")["files"]["result/" + src.name]
    )
    ys = rows(src)
    jobs = bind(arm, ys, old)
    for k, v in jobs.items():
        assert v == rows(dest / (k + ".jsonl"))
    before = [x for x in old[1] if x["arm"] == arm]
    official = {j["id"]: j for j in jobs["official"]}
    ic_jobs = {j["uid"] for j in jobs["ic"]}
    after = []
    combined = []
    for x, y, link in zip(before, ys, jobs["panel"], strict=True):
        assert link["prefix"]
        uid = link["uid"]
        score = x["scores"]
        if x["id"] in official:
            j = official[x["id"]]
            v = last(
                j, dest / ("official02" if arm == "demo" else "official") / "calls"
            )
            assert v.get("key") == j["key"]
            score = v.get("scores")
        if score:
            assert all(type(score[d]) == int and 1 <= score[d] <= 5 for d in DIMS)
        ic = x["ic"]
        status = x["status"]
        reason = x["reason"]
        if uid in ic_jobs:
            fs = list(D.glob("*/ic*/" + uid + ".ok"))
            ic = None
            status = "failed"
            reason = None
            if fs:
                (f,) = fs
                raw = read(f.with_suffix(".json"))
                assert (
                    raw["model"] == MODEL
                    and raw["choices"][0]["finish_reason"] == "stop"
                )
                assert read(f.with_suffix(".claim"))["key"] == uid
                g = parse(raw["choices"][0]["message"]["content"])
                assert g == read(f)
                ic = g["correctness_score"]
                status = g["status"]
                reason = g["reason"]
        r = dict(
            **link,
            **{d: score[d] if score else None for d in DIMS},
            scores=score,
            content=mean(score[d] for d in DIMS) if score else None,
            status=status,
            ic=ic,
            reason=reason,
            reuse_ic=uid not in ic_jobs,
            reuse_content=x["id"] not in official,
        )
        after.append(r)
        combined.append(
            dict(
                **r,
                old_content=x["content"],
                old_ic=x["ic"],
                old_status=x["status"],
                old_reason=x["reason"],
                question=old[0][x["uid"]]["QUESTION"],
                old_text=old[0][x["uid"]]["MODEL"],
                new_text=y["content"],
            )
        )
    return before, after, combined


def compare(a, b):
    return {m: paired(a, b, m) for m in ["content", "ic"]}


def build(tag):
    root = R / "full02"
    old = prepare()
    dest = R / tag
    dest.mkdir()
    total = []
    parts = {}
    groups = {}
    for arm in NAMES:
        x, y, z = gather(arm, old, root)
        total.extend(z)
        parts[arm] = y
        mask = [i for i, r in enumerate(y) if not r["same"]]
        groups[arm] = dict(
            n=len(y),
            changed=len(mask),
            prefix=sum(r["prefix"] for r in y),
            old_cap=sum(not r["old_stop"] for r in y),
            new_cap=sum(r["finish"] == "length" for r in y),
            old_avg=mean(r["old_length"] for r in y),
            new_avg=mean(r["length"] for r in y),
            max=max(r["length"] for r in y),
            old=summary(x),
            new=summary(y),
            effect=compare(y, x),
            changed_effect=compare([y[i] for i in mask], [x[i] for i in mask]),
        )
    pairs = {
        a + "-" + b: compare(parts[a], parts[b])
        for a, b in [("M2", "M1"), ("M2u", "M2"), ("M2u", "M1"), ("ce", "demo")]
    }
    stats = dict(
        groups=groups,
        pairs=pairs,
        ledger=ledger(),
        n=len(total),
        unique=len({r["id"] for r in total}),
        reused={d: sum(r["reuse_" + d] for r in total) for d in ("ic", "content")},
    )
    assert stats["n"] == 700 and stats["unique"] == 140
    lines(dest / "scores.jsonl", total)
    dump(dest / "stats.json", stats)
    lines(
        dest / "missing.jsonl",
        [r for r in total if r["content"] == None or r["ic"] == None],
    )
    print(stats["ledger"], stats["reused"])
    for k, r in groups.items():
        print(
            k,
            r["old_cap"],
            r["new_cap"],
            r["changed"],
            r["max"],
            r["new"]["status"],
            r["effect"],
        )
    print(pairs)
    table(dest, total)


def table(dest, total):
    def esc(x):
        return html.escape(str(x)) if x is not None else "缺分"

    with (dest / "逐题对照.html").open("x", encoding="utf8") as f:
        print(
            """<!DOCTYPE html><html lang="zh"><meta charset=utf-8><title>首答长度与评分</title>
        <style>body{font:16px/1.6 system-ui;margin:0 auto;color:#153445;max-width:1150px;padding:24px}
        header{background:white;position:sticky;top:0;padding:12px 0;border-bottom:2px solid #196b6a}
        summary{cursor:pointer;padding:12px}details{border-bottom:1px solid #ccc}
        article{display:grid;grid-template-columns:1fr 1fr;gap:24px}section{white-space:pre-wrap;overflow-wrap:anywhere}
        small{color:#506776}button,select,input{font:inherit;padding:4px}mark{background:#d6f4ec}</style>
        <h1>导师首答的 192 与 512 词元对照</h1><p>每组 140 人。绿色标出新增加的文字。四维为原四项均分，IC 为教学内容正确性。两者均为 1 至 5 分。</p>
        <header><select id="arm"><option value="">全部组别</option>""",
            file=f,
        )
        for k, v in NAMES.items():
            print(f'<option value="{k}">{v}</option>', file=f)
        print(
            """</select> <select id="scope"><option value="">全部回复</option><option value="changed">正文变化</option>
        <option value="cap">仍未结束</option><option value="lower">四维下降</option><option value="low">IC 不超过 2</option>
        <option value="miss">有缺分</option></select> <input id="query" placeholder="题号或关键词"> <b id="count"></b></header>""",
            file=f,
        )
        for r in total:
            flags = [
                k
                for k, v in [
                    ("changed", not r["same"]),
                    ("cap", r["finish"] == "length"),
                    ("lower", r["content"] != None and r["content"] < r["old_content"]),
                    ("low", r["ic"] in [1, 2]),
                    ("miss", r["ic"] == None or r["content"] == None),
                ]
                if v
            ]
            old, new = r["old_text"], r["new_text"]
            i = 0
            while i < min(len(old), len(new)) and old[i] == new[i]:
                i += 1
            print(
                f"""<details data-arm="{r["arm"]}" class="{" ".join(flags)}"><summary>{NAMES[r["arm"]]}　第 {r["i"]} 人　题号 {esc(r["q"])}
            {r["old_length"]} / {r["length"]} 词元　四维 {esc(r["old_content"])} / {esc(r["content"])}　IC {esc(r["old_ic"])} / {esc(r["ic"])}</summary>
            <p>{esc(r["question"])}</p><article><section>{esc(old)}<p><small>{esc(r["old_status"])}　{esc(r["old_reason"])}</small></p></section>
            <section>{esc(new[:i])}<mark>{esc(new[i:])}</mark><p><small>{esc(r["status"])}　{esc(r["reason"])}</small></p></section></article></details>""",
                file=f,
            )
        print(
            """<script>const $=x=>document.getElementById(x);function filter(){let n=0;for(let d of document.querySelectorAll('details')){
        d.hidden=!!(($('arm').value&&d.dataset.arm!==$('arm').value)||($('scope').value&&!d.classList.contains($('scope').value))||
        !d.textContent.includes($('query').value));if(!d.hidden)n++}$('count').textContent=n+' 份'}document.addEventListener('input',filter);filter()</script></html>""",
            file=f,
        )


if __name__ == "__main__":
    build(sys.argv[1])
