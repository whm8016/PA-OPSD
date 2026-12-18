"""Display unchanged baseline replies with matched card records and scope of the first decision."""
from html import escape
from .trace import BASE, ALIGN, read, fields, sha, Path, sys, re, Counter, json, write
from .prepare import RAW, unpack, parse


def run(src, out):
    assert __debug__
    out.mkdir()
    original = BASE/"generate/responses.jsonl"
    assert sha(original)==json.loads((src/"summary.json").read_text("utf8"))["dev"]["42"]["sha"]
    raw={v["sample_id"]:v for v in read(RAW.parent/"dev_prompts.jsonl")}
    groups=Counter()
    lines=[]
    rows=[]
    for t, z, card in zip(read(src/"dev42.jsonl"), read(original), read(ALIGN/"panel01/inputs/dev.jsonl"), strict=True):
        assert z["id"]==card["id"]
        head,c,_=fields(card["public"][1]["content"])
        _, history=unpack(raw[z["id"]])
        d=t["decision"]
        if d and t["digit"]!="right":
            group={"eligible_wrong":"分岔后提到错题","outside":"分岔后写出卡外题","other_right":"答对题被排除"}[t["source"]]
        elif not d and not t["only_success"]:
            group=("无方括号" if "[" not in z["content"] else
                   "缺少两类候选" if set(t["choices"].values())!={0,1} else "分岔前离开候选")
        else:
            group="通过且触发" if d else "通过未触发"
        groups[group]+=1
        records=[]
        for s in c["可引用历史"]:
            v=parse(s)
            k=v["qid"]
            repeats=[parse(x) for x in history if x.startswith("["+k+"]\n")]
            assert repeats
            note="候选答对" if t["choices"].get(k)==1 else "候选答错" if k in t["choices"] else "未列为候选"
            records.append(dict(text=s,kind=note,events=[str(x["date"])+" "+x["result"] for x in repeats]))
        label="未触发" if not d else "第 "+str(d["k"]+1)+" 个词元，已写到 "+d["lexical"]+d["prefix"]
        rows.append(dict(i=t["i"],qid=t["q"],group=group,history=records,readout=label,content=z["content"]))
        old="".join("<h4>"+r["kind"]+"　历史出现 "+str(len(r["events"]))+" 次</h4><pre>"+escape(r["text"])+"</pre>"+
                    ("<p>"+escape(" · ".join(r["events"]))+"</p>" if len(r["events"])>1 else "") for r in records)
        lines.append(f'<details data-g="{group}"><summary><b>第 {t["i"]} 人　题 {t["q"]}</b>　{group}　{escape(z["content"][:34])}…</summary>'
                     f'<div><section><h3>当前题与原卡记录</h3><pre>{escape(head)}</pre>{old}</section>'
                     f'<section><h3>原联合 42</h3><p>{escape(label)}</p><pre>{escape(z["content"])}</pre></section></div></details>')
    assert groups=={"分岔后提到错题":12,"分岔后写出卡外题":2,"答对题被排除":1,"无方括号":7,
                    "缺少两类候选":5,"分岔前离开候选":1,"通过且触发":81,"通过未触发":31}
    write(out/"details.jsonl",rows)
    options="".join(f'<option value="{g}">{g} · {groups[g]}</option>' for g in groups)
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>原卡引用逐条复核</title><style>body{max-width:1080px;margin:auto;padding:4vw;color:#172f3a;background:#f5f6f2;font:16px/1.7 system-ui}
details{background:white;margin:9px 0;border:1px solid #dee4de;padding:14px;border-radius:7px}summary{cursor:pointer}
b,h3,h4{color:#116760}div{display:grid;grid-template-columns:1fr 1fr;gap:4%}pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}
select,input{max-width:100%;padding:10px;font:inherit;border:1px solid #97b2ad}nav{position:sticky;top:0;background:#f5f6f2;padding:12px 0}
@media(max-width:750px){div{display:block}}</style><h1>模型写下的旧题号，和卡上记录一致吗？</h1>
<p>联合 42　固定开发集 140 人　113 人只引卡内有答对记录的异题。27 人未通过，其中 14 人能定位分岔。第 47 人引用的题出现两次，两次都答对，但被唯一性规则排除。未写题号也可能是合适的教学选择。</p>
<p>下表按首个分岔归类。通过要求整篇至少出现一个单独方括号异题，且所引异题均在卡上有答对记录。展开可查看未经改写的回复和公开卡片。没有新的评分。</p>
<nav><select id="pick"><option value="">全部类别</option>"""+options+"""</select> <input id="needle" placeholder="搜索题号或原文"> <span id="count"></span></nav>"""+''.join(lines)+"""
<script>const a=document.querySelector('#pick'),b=document.querySelector('#needle'),c=document.querySelector('#count');
function show(){let n=0;for(const d of document.querySelectorAll('details')){d.hidden=!!((a.value&&d.dataset.g!==a.value)||!d.textContent.includes(b.value.trim()));if(!d.hidden)n++}c.textContent=n+' 人'}
a.onchange=b.oninput=show;show()</script></html>"""
    (out/"引用复核.html").write_text(page,"utf8")
    print(groups)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
