"""Read-only local result browser. Show post-evaluation facts separately."""
import json
import sys
from pathlib import Path
from html import escape
from .compare import read, sha, vector, PACK, NAMES, fields

def run(root,dest):
    source=read(PACK/"public.jsonl")
    joined=read(root/"compare01/paired.jsonl")
    d=read(root/"dispatch01/dispatch.jsonl")
    f=read(root/"freeze01/selection.jsonl")
    refs=read(root/"timeline02/dev.jsonl")
    compare=read(root/"replay01/paired.jsonl")
    html=[]
    counts={}
    arms={"uniform":"原联合 42","joint314":"联合 314","paired":"换序修订","repair":"修订示范","sft420":"继续 SFT 42","sft314":"继续 SFT 314"}
    states={"on_right":"卡内答对","on_wrong":"卡内答错","prior_right":"早于 · 卡外答对","prior_wrong":"早于 · 卡外答错","same_right":"同秒答对","same_wrong":"同秒答错","duplicate":"重复号"}
    for i,(p,t,v,a,g,u) in enumerate(zip(source,joined,d,f,refs,compare,strict=True),1):
        assert len({r["id"] for r in (p,t,v,a,g,u)})==1
        head,card,_=fields(p["public"][1]["content"])
        for mode,choice in (("dispatch",v),("select",a)):
            arm=choice["choices"]["main"]
            if arm=="uniform":continue
            assert (u if mode=="dispatch" else t)["source"]["main"]==arm
            def score(name):return vector(t["scores"][name])
            diff=score(arm)[4]-score("uniform")[4]
            s="gain" if diff>0 else "loss" if diff<0 else "tie"
            counts[mode,s]=counts.get((mode,s),0)+1
            extra= ("分流概率 %.3f"%v["p"]["main"] if mode=="dispatch" else "检索首选 [%s] · %.3f"%(a["top"],a["prob"]))
            extra+="　→　"+arms[arm]
            tags="　".join("["+key+"] "+states[z] for key,z in zip(g["refs"],g["single"],strict=True)) or "未点名异题"
            note="".join("<p>"+escape(z)+"</p>" for z in card["可引用历史"]) or "空卡"
            def section(name):
                w=score(name)
                return f'<section><h3>{arms[name]}　{w[4]:.2f}</h3><aside>历史 {w[0]:.0f}　策略 {w[1]:.0f}　连贯 {w[2]:.0f}　易懂 {w[3]:.0f}</aside><p>{escape(p["texts"][NAMES.index(name)])}</p></section>'
            html.append(f'''<article data-mode="{mode}" data-sign="{s}" data-same="{int(bool(g["same"]))}">
            <strong class="{s}">{diff:+.2f}</strong><small>序号 {i}　题号 {g["qid"]}　{extra}</small>
            <p class="question">{escape(head.strip().split("知识点:")[0].split(chr(10),2)[2].strip())}</p>
            <details><summary>查看模型输入的旧题记录</summary>{note}</details>
            <aside>事后复核　参考正文点名的旧题　{escape(tags)}</aside>
            <main>{section("uniform")}{section(arm)}</main></article>''')
    print(counts)
    assert counts=={("dispatch","gain"):21,("dispatch","loss"):14,("dispatch","tie"):7,("select","gain"):1,("select","tie"):2}
    doc="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1"><title>两种分流方法的逐人记录</title>
<style>body{margin:auto;padding:2% 4%;max-width:1140px;font:16px/1.75 "Microsoft YaHei",sans-serif;color:#18394d;background:#f2f6f6}h1{font-size:1.9rem;line-height:1.4}h3{margin:.6em 0 0}nav{position:sticky;top:0;background:#13364a;color:white;border-radius:.6em;padding:.7em}select{font:inherit;padding:.25em;margin:.1em .55em .1em 0;border:none;border-radius:.35em}article{padding:1.6em;margin:1.25em 0;border-radius:.7em;background:white}strong{float:right;padding:.1em .5em;border-radius:.3em}.gain{background:#d7f5e8;color:#12694c}.loss{background:#ffe7e0;color:#912c19}.tie{background:#eceef0}main{display:grid;grid-template-columns:1fr 1fr;gap:1.8em}article p{white-space:pre-wrap;overflow-wrap:anywhere}aside,small{color:#4c6878}aside{background:#f3f6f7;padding:.25em .6em;margin:.7em 0;font-size:.92em}.question{font-size:1.07em;font-weight:600}summary{color:#11658d;cursor:pointer}details p{font-size:.94em;border-left:3px solid #c7dade;padding-left:1em}@media(max-width:720px){main{grid-template-columns:1fr;gap:0}nav{font-size:13px}article{padding:1em}}</style>
<small>PA-OPSD　/　开发集 140 人　/　原始回复与既有 Content 评分</small>
<h1>换了哪份回复，学生得到的提示有什么变化？</h1>
<p>生成前分流换了 42 份，21 胜、7 平、14 负，全体均分差 +0.0036。概率门槛选稿换了 3 份，1 胜、2 平，全体均分差 +0.0161。这里仅列发生变化的记录。参考题号和评分在选择锁定后接入。时间相同无法判断先后。</p>
<nav><select id="mode" aria-label="实验"><option value="dispatch">生成前分流</option><option value="select">高概率旧题选稿</option></select><select id="sign" aria-label="得分差"><option value="">全部得分变化</option><option value="gain">上升</option><option value="loss">下降</option><option value="tie">不变</option></select><label><input type="checkbox" id="same">参考含同秒题</label>　<span id="n" aria-live="polite"></span></nav>"""+"".join(html)+"""
<script>const get=k=>document.getElementById(k);function draw(){let n=0; for(const el of document.querySelectorAll('article')){const d=el.dataset;el.hidden=(get('mode').value!==d.mode || (get('sign').value && get('sign').value!==d.sign) || (get('same').checked && d.same==='0'));if(!el.hidden)n++}get('n').textContent=n+' 份';window.scrollTo(0,0)}document.addEventListener('change',draw);draw()</script></html>"""
    with dest.open("x",encoding="utf8") as w:w.write(doc)
    print(sha(dest))

if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
