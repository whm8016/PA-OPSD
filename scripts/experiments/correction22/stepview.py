"""Build a local, standalone reader from the sealed short-continuation decisions."""
import sys
import re
from pathlib import Path
from html import escape
from collections import Counter
from tokenizers import Tokenizer
from . import R, SRC, dump, sha, rows, read, hidden

LABELS={"neutral":"通用提醒","rule":"只给数学关系","review":"DeepSeek 原批评",
        "base":"420 SFT 起点","ce":"纯 CE","mix":"各半","kl":"纯 KL"}
MARK={"P":"说对","E":"说错","U":"未定"}
TEMPLATE=SRC/"stepview.html"
TOKENIZER=Path("data/models/qwen2.5-7b-instruct-a09a354/tokenizer.json")


def load():
    check=R/"growcheck01"
    meta=read(check/"verified.json")
    src=R/meta["blind"]
    assert meta["segments"]==684 and meta["pool"]==128 and meta["job"]=="grow_fit51"
    assert meta["people"]==sha(check/"people.jsonl") and meta["lock"]==sha(src/"lock.json")
    lock=read(src/"lock.json")
    assert lock["marks"]==sha(src/"marked.jsonl") and lock["setup"]==sha(src/"setup.json")
    assert read(src/"setup.json")["masked"]==sha(src/"masked.jsonl")
    pilot=read(R/meta["job"]/"verified.json")
    assert pilot["data"]==sha(R/meta["job"]/"responses.jsonl")
    saved={(x["i"],x["arm"]):x for x in rows(R/meta["job"]/"responses.jsonl")}
    assert len(saved)==684
    cards=rows(src/"masked.jsonl")
    marks=rows(src/"marked.jsonl")
    pool=rows(check/"people.jsonl")
    toks=Tokenizer.from_file(str(TOKENIZER))
    out=[]
    for x,y in zip(cards,marks,strict=True):
        p=pool[x["i"]]
        assert x["n"]==y["n"] and x["q"]==p["q"] and x["prefix"]==p["prefix"]
        assert p["criterion"]==x["criterion"] and set(LABELS)==set(p["answers"])
        for k,z in p["answers"].items():
            h=p["index"][k]
            assert z["text"]==x["values"][h]==saved[(p["i"],k)]["text"]
            assert z["tokens"]==saved[(p["i"],k)]["tokens"]
            assert z["mark"]==y["marks"][h] and z["why"]==y["reasons"][h]
            assert z["match"]==(z["first"]==p["new"])
        out.append(dict(n=p["i"]+1,q=p["q"],question=x["question"].split("知识点:")[0].replace("$$","").strip(),
             text=p["prefix"],criterion=p["criterion"],ans=p["answers"],image=p["image"],
             new=toks.decode([p["new"]]),old=toks.decode([p["old"]])))
    assert len(out)==22 and len({z["n"] for z in out})==22
    for arm in LABELS:
        val=meta["stats"]["all"]["by"][arm]
        a=Counter(w["ans"][arm]["mark"] for w in out)
        assert (a["P"],a["E"],a["U"])==(val["correct"],val["error"],val["unresolved"])
        assert val["selected"]==sum(w["ans"][arm]["match"] for w in out)
    files=[TEMPLATE,Path(__file__),TOKENIZER,check/"verified.json",check/"people.jsonl",src/"setup.json",
        src/"masked.jsonl",src/"marked.jsonl",src/"lock.json",R/meta["job"]/"responses.jsonl",R/meta["job"]/"verified.json"]
    return sorted(out,key=lambda s:s["n"]),{str(f):sha(f) for f in files}


def badge(a):
    q=a["mark"]
    return f'<span class="badge {q}">{MARK[q]}</span>'


def view(a):
    n=a["n"]
    image=" · 题面缺图" if a["image"] else ""
    show=lambda s:escape(s.replace("\n","↵").replace(" ","␣"))
    lines=[]
    for k,t in LABELS.items():
        if k=="neutral":lines.append('<h3>同一位冻结教师 <span>换一条提示</span></h3>')
        if k=="base":lines.append('<h3>撤掉备课和批评 <span>公开输入与同一前文</span></h3>')
        r=a["ans"][k]
        match='<small>首词吻合</small>' if r["match"] else ""
        marker="遇停止词" if r["stop"] else "达到长度上限"
        lines.append(f'<div class="answer" data-arm="{k}"><div><strong>{t}</strong>{badge(r)}{match}</div>'
            f'<div><div class="literal">{escape(r["text"])}</div><div class="reason">{escape(r["why"])}'
            f'<span>　·　{marker}</span></div></div></div>')
    return f"""<section id="s{n}" hidden><div class="head">第 {n} 人　·　题号 {escape(str(a['q']))}{image}</div>
<div class="question">{escape(a['question'])}</div>
<blockquote><b>原稿停在这里</b><div class="literal">{escape(a['text'])}</div></blockquote>
<div class="rule"><b>这一处看什么</b>{escape(a['criterion'])}</div>
<div class="pair">事先指定的原词 → 修订词　<code>{show(a['old'])}</code> → <code>{show(a['new'])}</code></div>
{''.join(lines)}</section>"""


def run(tag):
    assert re.fullmatch("stepview[0-9]+",tag)
    work=R/tag
    work.mkdir()
    data,inputs=load()
    opt="".join(f'<option value="{x["n"]}">第 {x["n"]} 人　·　题 {x["q"]}</option>' for x in data)
    html=TEMPLATE.read_text("utf8").replace("<!--OPTIONS-->",opt).replace("<!--ROWS-->","".join(map(view,data)))
    assert html.count('data-arm="')==154 and html.count("<option ")==22
    dest=work/"同前文七种接法.html"
    dest.write_text(html,encoding="utf8",newline="\n")
    dump(work/"verified.json",dict(html=sha(dest),inputs=inputs,people=22,clips=154,steps=0,api=0,forward=0))
    print(tag,len(data),sha(dest))


if __name__=="__main__":
    hidden()
    run(*sys.argv[1:])
