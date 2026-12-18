"""Standalone local review. Only reads verified artifacts, never calls a model."""
import json
import sys
from pathlib import Path
from .effects import ALIGN, BASE, fields, load, read, sha
from ..harness.cross_scores import vector
from .viewer import HTML
from .swap_read import ARMS, verify_free
NAMES = ("uniform", *ARMS)


def dataset(p):
    results = load(p / "generated01/summary.json")
    info = read(p / "generated01/by_student.jsonl")
    scores = read(p / "model_stats01/paired.jsonl")
    cards = read(ALIGN / "panel01/inputs/dev.jsonl")
    panel = {r["i"]: r for r in read(p / "mathstats01/pairs.jsonl")}
    tree = {r["i"]: r for r in read(p / "readout01/probabilities.jsonl")}
    d = p / "tree_full"
    verify_free(p, d, "full", load(d / "receipt.json"))
    rev = {a:read(d / (a + ".jsonl")) for a in ARMS}
    freetext = read(p / "readout01/free.jsonl")
    prefix = read(p / "guard01/dev42.jsonl")
    assert len(freetext)==140
    replies = {}
    for k in NAMES:
        f = (BASE if k == "uniform" else p / k) / "generate/responses.jsonl"
        assert sha(f) == results["source"][k]
        replies[k] = read(f)
    assert len(panel) == 36 and len(tree) == 95 and len(info) == 140
    assert all(len(r) == 140 for r in replies.values())
    rows = []
    for d, s, card in zip(info, scores, cards, strict=True):
        i, q = d["i"], d["q"]
        assert i == s["i"] == len(rows) + 1 and q == s["qid"]
        assert d["id"] == s["id"] == card["id"]
        head, facts, footer = fields(card["public"][1]["content"])
        assert head.splitlines()[1] == "[" + q + "]"
        assert d["fixed"] == (i in tree)
        if i in panel:
            assert panel[i]["q"] == q
        if i in tree:
            assert tree[i]["q"] == q and prefix[i-1]["id"] == d["id"]
        row = dict(i=i, q=q, head=head.strip(), footer="预测诊断："+footer.strip(),
                   history=facts["可引用历史"])
        if i in tree:
            z = prefix[i-1]["decision"]
            row["prefix"] = z["lexical"] + z["prefix"]
        for k in NAMES:
            value = vector(s["scores"][k])
            z = replies[k][i - 1]
            assert z["id"] == d["id"]
            out = dict(d[k], text=z["content"], reused=s["source"][k] != k,
                       score=None if value is None else value.tolist())
            if k != "uniform":
                assert rev[k][i-1]["id"] == s["id"] and freetext[i-1]["i"]==i
                out.update(back=rev[k][i-1]["content"],both=freetext[i-1][k]["both"],
                           reverse=freetext[i-1][k]["reverse"])
                if i in tree:
                    out["prob"] = tree[i][k]["original"]
                    out["rev"] = tree[i][k]["reverse"]
                if i in panel:
                    out["math"] = panel[i][k]
            row[k] = out
        rows.append(row)
    return rows


def render(rows):
    html=HTML.replace("teacher","repeat").replace("evidence","swap")
    html=html.replace("教师对照","重复原卡").replace("证据监督","定点换序").replace("证据组","换序组")
    html=html.replace("旧题引用与教学质量","定点换序与教学质量").replace("引用了哪道旧题，给了什么提示？","只换两条旧题，讲解会有什么变化？")
    html=html.replace("选择一种变化，逐题核对原文。","分数仅评原卡。展开倒序回复，可核对模型是否跟着位置走。")
    html=html.replace("const tests=[","const tests=[")
    html=html.replace("]];\ntests.forEach", "],\n"
        " ['双序均达标 · 由否到是',r=>!r.repeat.both&&r.swap.both],\n"
        " ['双序均达标 · 由是到否',r=>r.repeat.both&&!r.swap.both],\n"
        " ['两组双序均达标',r=>r.repeat.both&&r.swap.both]];\ntests.forEach")
    html=html.replace("if(z.prob!=null)", "if(z.back!=null){let v=add(a,'details');"
        "add(v,'summary','倒序回复 · '+(z.reverse?'仅引答对异题':'未达引用条件'));"
        "add(v,'p',z.back||'空回复');}if(z.prob!=null)")
    assert '双序均达标' in html and '倒序回复 ·' in html
    return html.replace("__ROWS__",json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c"))


if __name__=="__main__":
    p,dest=map(Path,sys.argv[1:])
    data=dataset(p)
    dest.mkdir()
    f=dest/"换序与教学.html"
    f.write_text(render(data),"utf8")
    print(len(data),sha(f))
