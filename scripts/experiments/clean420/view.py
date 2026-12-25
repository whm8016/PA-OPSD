"""Offline inspection only. Never export the learner key, history payload, or blind prompts."""
import base64
import hashlib
import json
import re
from pathlib import Path

from . import R, rows, read, source, edits, AUD


def _figures(q):
    root = Path("data/xes3g5m/official/XES3G5M/metadata/images")
    out = []
    for name, digest in q["image_sha256"].items():
        if not re.fullmatch(r"question_\d+-image_\d+", name):
            raise ValueError("Unexpected figure name")
        path = root / (name + ".png")
        if not path.is_file():
            continue
        image = path.read_bytes()
        if hashlib.sha256(image).hexdigest() != digest:
            raise ValueError("Figure checksum mismatch " + name)
        out.append([name, base64.b64encode(image).decode("ascii")])
    return out


def _snapshot(folder):
    old = source()
    draft = edits()
    data = list(rows(folder / "candidate.jsonl"))
    ev = list(rows(folder / "evidence.jsonl"))
    questions = list(rows(folder / "questions.jsonl"))
    if len(old) != 420 or len({q["qid"] for q in questions}) != len(questions) or len(questions) != 112:
        raise ValueError("Expected 420 rows and 112 distinct questions")
    qs = {q["qid"]: {**{k: q[k] for k in ("slots", "proof", "guide", "avoid", "limit")},
                     "figures": _figures(q)} for q in questions}
    keys = read(AUD / "config.json")["keys"]
    items = []
    for i, (x, y, z, key) in enumerate(zip(old, data, ev, keys, strict=True), 1):
        if not (x["id"] == y["id"] == z["id"] == key and i == z["i"]
                and x["public"] == y["public"] and z["qid"] in qs
                and hashlib.sha256(y["content"].encode()).hexdigest() == z["content_sha"]):
            raise ValueError(f"Row {i} mismatched")
        chosen = {v["index"] for v in z["chosen"]}
        hist = [dict(num=v["id"], pos=v["index"]+1, used=v["index"] in chosen,
                     correct=v["correct"], gap=v["delta_seconds"], text=v["record"])
                for v in z["events"]]
        reason = draft[i]["why"]
        if draft[i]["content"] != y["content"]:
            # A historical snapshot may predate the current patch. Never borrow its reason.
            reason = "当前编辑记录已更新，本快照未匹配到修订依据。"
            for f in sorted(R.glob("edit_?.txt")) + sorted(R.glob("patch_??.txt")):
                for s in f.read_text(encoding="utf-8-sig").splitlines():
                    if s.startswith(str(i) + "|"):
                        idx, refs, why, text = s.split("|")
                        if text.strip() == y["content"]:
                            reason = why.strip()
        items.append(dict(i=i, qid=z["qid"], now=z["question"], before=x["content"],
                          after=y["content"], why=reason, tier=z["tier"], notes=z["source_notes"],
                          outside=z["outside"], conflict=z["diagnosis_conflict"],
                          tokens=z["token_lengths"][1:], hist=hist,
                          strategy=x["public"][1]["content"].split("教学策略：")[-1].splitlines()[0]))
    if set(qs) != {x["qid"] for x in items}:
        raise ValueError("Question coverage mismatch")
    if (folder / "review.jsonl").is_file():
        for item, review in zip(items, rows(folder/"review.jsonl"), strict=True):
            if (item["i"] != review["i"] or review["status"] != "pass"
                    or review["hash"] != hashlib.sha256(item["after"].encode()).hexdigest()):
                raise ValueError("Review mismatch")
            item["decision"] = review["adjudication"]
            item["again"] = bool(review["second_read"])
    return {"items": items, "questions": qs}


def render(folder: Path):
    folder = Path(folder)
    pack = json.dumps(_snapshot(folder), ensure_ascii=False, separators=(",", ":"))
    # JSON data only, not interpolated into scripts or HTML fragments.
    template = _PAGE
    if (folder / "review.jsonl").is_file():
        template = template.replace("内部审阅 · 候选快照","SFT420-Clean-v1 · 内部复核").replace(
            "不代表已验收或模型效果","版本以同目录 release.json 为准。复核由模型完成，尚未验证训练效果"
        ).replace("候选","修订稿")
    page = template.replace("<!--PAYLOAD-->", pack.replace("<", r"\u003c").replace(">", r"\u003e"))
    target = folder / "逐条对照.html"
    with target.open("x", encoding="utf8", newline="\n") as f:
        f.write(page)
    return target


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>LongTutor · 420 条教学回复逐条对照</title>
<style>
*{box-sizing:border-box}
body{--ink:#193544;--sub:#516977;--line:#d8e2e3;--teal:#075f55;--pale:#eaf6f1;
margin:0;background:#f3f6f6;color:var(--ink);font:16px/1.75 "Microsoft YaHei",system-ui,sans-serif}
main{width:min(1270px,96%);margin:26px auto 50px}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,3vw,30px);letter-spacing:.02em}
h2{font-size:20px}h3{font-size:15px;margin-bottom:5px}
.brand{color:var(--teal);letter-spacing:.15em;font-size:13px;font-weight:bold}
.stats{display:flex;flex-wrap:wrap;gap:20px;color:var(--sub);font-size:14px}
.stats b{display:block;font:600 24px/1.1 system-ui;color:var(--ink)}
aside{margin:14px 0 18px;border-left:4px solid #c28d3c;background:#fff7e8;color:#68441d;padding:10px 16px;font-size:14px}
form,.foot,.pills,.nav,.line{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
form{margin-bottom:18px;align-items:flex-end}
label{font-size:13px;font-weight:600;color:var(--sub)}
input,select,button{font:inherit;font-size:14px;color:var(--ink);background:white;max-width:100%;padding:8px 12px;border:1px solid #c6d5d7;border-radius:7px;min-height:42px}
input,select{display:block;margin-top:4px;width:100%;font-weight:400}
button,summary{cursor:pointer}button:disabled{opacity:.48;cursor:default}
button:enabled:hover{background:var(--pale);border-color:var(--teal)}
:focus-visible{outline:3px solid #3c8cda;outline-offset:2px}
.search{flex:1 1 195px}.box{display:grid;grid-template-columns:248px minmax(0,1fr);gap:18px}
.nav{justify-content:space-between;margin-bottom:6px}.nav strong{font-size:15px}.nav button{padding:5px 10px}
nav{align-self:start;position:sticky;top:12px}
#list{display:grid;gap:4px;max-height:calc(100vh - 110px);overflow:auto;padding:4px 5px 8px 3px}
#list button{text-align:left;padding:8px 12px;line-height:1.5;border-color:transparent}
#list button[aria-current=true]{background:var(--teal);color:white}
#list small{font-size:12px;display:block;opacity:.86}
article{background:white;border:1px solid var(--line);border-radius:14px;padding:21px 24px;overflow-wrap:anywhere;min-width:0}
.line,.foot{justify-content:space-between}.foot{padding-top:16px;border-top:1px solid var(--line);margin-top:20px}
.pills{gap:6px}.pill{font-size:13px;border-radius:6px;background:#edf2f5;color:#384f62;padding:2px 8px}
.good{color:var(--teal);background:var(--pale)}.warn{background:#fff1e6;color:#843d1c}
.muted,small{font-size:14px;color:var(--sub)}button small{color:inherit}
.stem{margin:13px 0 8px;font-size:17px;white-space:pre-line}
.compare{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:16px 0}
.compare section{background:#f5f6f8;border-radius:10px;padding:16px}
.compare section+section{background:var(--pale);color:#113e38}
.copy{white-space:pre-wrap;line-height:1.9}
.why{margin:10px 0 15px;padding-left:12px;border-left:3px solid #4e9687}
details{border-top:1px solid var(--line);padding:9px 0}summary{font-weight:600;padding:4px 0}
.event{padding:10px 13px;border:1px solid var(--line);margin:8px 0;border-radius:8px;background:#fafcfc}
.event.used{border-left:4px solid #168270}.event p{margin-top:4px;white-space:pre-line}
.figures{display:flex;align-items:flex-start;flex-wrap:wrap;gap:10px;margin:10px 0}
figure{margin:0;max-width:100%;font-size:12px;color:var(--sub)}
img{max-width:100%;max-height:240px;object-fit:contain}
dl{display:grid;grid-template-columns:88px 1fr;margin:8px 0;gap:8px;font-size:15px}
dt{font-weight:600}dd{margin:0;white-space:pre-wrap}
#empty{background:white;padding:24px;border-radius:10px}
@media(max-width:850px){.box,.compare{grid-template-columns:minmax(0,1fr)}nav{position:static}#list{display:flex;overflow:auto}#list button{min-width:160px}
article{padding:15px}main{width:94%;margin-top:12px}.stats{gap:13px}.stats b{font-size:19px}
form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}.search{grid-column:1/-1}
select,input{padding:7px}.compare section{padding:12px}dl{display:block}dd{margin-bottom:8px}}
@media print{nav,form,.foot{display:none}.box{display:block}article{padding:0;border:none}body{background:white}}
</style></head>
<body><main>
<header><div><div class="brand">LONGTUTOR　/　SFT 420</div><h1>教学回复逐条对照</h1></div><div class="stats" id="stats"></div></header>
<aside><b>内部审阅 · 候选快照</b>　此页展示训练回复与核查依据，不代表已验收或模型效果。原稿分类来自一次模型判读，类别以主要问题互斥计数。历史仅限学生可见且严格早于当前题的作答，不能证明其具体解法或用时。原图与解题依据仅供核查，学生模型只读文本。原外置诊断仍有同秒输入风险。</aside>
<form id="filters">
<label>行号<input id="idx" size="7" type="search" inputmode="numeric" placeholder="如 243"></label>
<label>当前题号<input id="qid" size="9" type="search" inputmode="numeric" placeholder="如 448"></label>
<label>原稿主类<select id="tier"><option value="">全部类别</option></select></label>
<label>核查范围<select id="flag"><option value="">全部样本</option></select></label>
<label class="search">全文搜索<input id="words" type="search" placeholder="题干、正文、历史题号或修订理由"></label>
<button type="reset">重置</button></form>
<div class="box">
<nav aria-label="样本列表"><div class="nav"><strong id="count" aria-live="polite"></strong><button id="prev" aria-label="上一条">←</button><button id="next" aria-label="下一条">→</button></div><div id="list"></div></nav>
<div><p id="empty" hidden>没有匹配的行。请调整筛选条件或重置。</p><article id="card"></article></div>
</div></main>
<script type="application/json" id="payload"><!--PAYLOAD--></script>
<script>
"use strict";
const $=id=>document.getElementById(id), {items,questions}=JSON.parse($("payload").textContent);
const elem=(tag,txt="",cls="")=>{const el=document.createElement(tag);el.className=cls;el.textContent=txt;return el};
const add=(parent,tag,txt,cls)=>parent.appendChild(elem(tag,txt,cls));
const pill=(parent,txt,cls="")=>add(parent,"span",txt,"pill "+cls);
const button=(txt,act,disabled=false)=>{const b=elem("button",txt); b.type="button"; b.onclick=act;b.disabled=disabled;return b};
function fold(parent,title,open=false){const f=add(parent,"details");f.open=open;add(f,"summary",title);return f}
function pair(dl,label,value){add(dl,"dt",label);add(dl,"dd",value)}
function gap(t){return [[86400,"天"],[3600,"小时"],[60,"分"],[1,"秒"]].map(([n,u])=>{let v=Math.floor(t/n);t%=n;return v?v+u:""}).join("")}
function stem(t){return t.split("知识点:")[0].replace(/^\[\d+\]\s*/,"").replace(/\$\$/g,"").trim()}
const when=t=>(t.match(/时间: ([^\n]+)/)||["",""])[1].replace("T"," ");
const selected=x=>x.hist.some(h=>h.used);
const flags={
 "有旧题依据":selected,"候选未引旧题":x=>!selected(x),"可见历史为空":x=>!x.hist.length,
 "原稿有卡外题号":x=>x.outside.length,"原稿有代答提示":x=>x.notes.some(n=>/^(全答|分答)/.test(n)),
 "含图占位":x=>x.now.includes("question_"),"预测与参考诊断不同":x=>x.conflict,
 "原稿超过192词元":x=>x.tokens[0]>192
};
for(const [txt,n] of [["条原稿",items.length],["个当前题号",Object.keys(questions).length],["条引入旧题",items.filter(selected).length],["条含图",items.filter(flags["含图占位"]).length]]){
 const d=add($("stats"),"div");add(d,"b",n);d.append(txt)
}
for(const cat of new Set(items.map(x=>x.tier)))$("tier").add(new Option(cat+" · "+items.filter(x=>x.tier===cat).length,cat));
for(const [label,test] of Object.entries(flags))$("flag").add(new Option(label+" · "+items.filter(test).length,label));
let found=[],pos=0;
function show(k,scroll=false){
 const card=$("card");card.replaceChildren();pos=k;
 $("empty").hidden=found.length>0;card.hidden=!found.length;
 $("prev").disabled=k<=0;$("next").disabled=k>=found.length-1;
 $("count").textContent=found.length?(k+1)+" / "+found.length+" 条":"0 条";
 const active=$("list").children[k];for(const b of $("list").children)b.setAttribute("aria-current",b===active);
 if(!found.length)return;
 if(active){
  const list=$("list");const ar=active.getBoundingClientRect(),lr=list.getBoundingClientRect();
  if(ar.bottom>lr.bottom||ar.top<lr.top)list.scrollTop+=ar.top-lr.top-30;
  if(ar.right>lr.right||ar.left<lr.left)list.scrollLeft+=ar.left-lr.left-5;
 }
 const x=found[k],q=questions[x.qid],line=add(card,"div","","line");
 add(line,"h2","第 "+x.i+" 行　·　题号 "+x.qid);
 const tags=add(line,"div","","pills");pill(tags,x.tier);
 if(x.outside.length)pill(tags,"原稿引用卡外编号","warn");
 if(x.conflict)pill(tags,"诊断不一致","warn");
 add(card,"p",stem(x.now),"stem");
 add(card,"p",when(x.now)+"　·　"+x.now.split("结果: ").pop()+"　·　教学策略 "+x.strategy,"muted");
 if(q.figures.length){
  const f=fold(card,"查看核验用原图 · "+q.figures.length+" 张");
  if(x.qid==="5812")add(f,"p","题面三个选项复用了同一图片占位符。下方按原文件编号展示，无法据占位符推断选项。","muted");
  const g=add(f,"div","","figures");
  for(const [name,encoded] of q.figures){const figure=add(g,"figure"),img=add(figure,"img");img.alt=name;img.src="data:image/png;base64,"+encoded;add(figure,"figcaption",name)}
 }
 const duo=add(card,"div","","compare");
 for(const [title,body,tok] of [["原始回复",x.before,x.tokens[0]],["候选回复",x.after,x.tokens[1]]]){
  const s=add(duo,"section"),h=add(s,"div","","line");add(h,"h3",title);add(h,"small",tok+" 词元（含结束符）");add(s,"p",body,"copy")
 }
 const why=add(card,"div","","why");add(why,"h3","本次修订依据");add(why,"p",x.why);
 if(x.decision!==undefined){
   if(x.decision){add(why,"h3","复核分歧与裁决");add(why,"p",x.decision)}
   add(why,"small","交叉审阅 · 终稿盲审"+(x.again?" · 追加复读":"")+" · 无未决项")
 }
 const used=x.hist.filter(h=>h.used),others=x.hist.filter(h=>!h.used);
 const hf=fold(card,"可见历史　"+x.hist.length+" 条，候选引用 "+used.length+" 条",true);
 if(!used.length)add(hf,"p",others.length?"这一版直接从本题入手。":"学情卡没有可引用记录。不能由此判断学生没有练习过。","muted");
 function event(parent,h){
  const b=add(parent,"div","","event"+(h.used?" used":""));
  const head=add(b,"div","","pills");if(h.used)pill(head,"候选引用","good");
  add(head,"b","卡内第 "+h.pos+" 条 · 题号 "+h.num);
  pill(head,h.correct?"答对":"答错",h.correct?"good":"warn");
  add(head,"small",when(h.text)+"　早于当前题 "+gap(h.gap));add(b,"p",stem(h.text))
 }
 for(const h of used)event(hf,h);
 if(others.length){const more=fold(hf,"其他可见旧题 · "+others.length+" 条");for(const h of others)event(more,h)}
 const m=fold(card,"数学核验　·　"+q.limit+"　·　含解答，仅供审阅");
 const dl=add(m,"dl");for(const [label,key] of [["所求","slots"],["推导与局限","proof"],["可用引导","guide"],["避免","avoid"]])pair(dl,label,q[key]);
 const n=fold(card,"原稿风险记录　·　"+x.tier);
 if(x.outside.length)add(n,"p","卡外编号 "+x.outside.join("、")+"。卡外不等于虚构，但不能直接当成学生可见证据。");
 for(const note of x.notes)add(n,"p",note);
 if(!x.notes.length&&!x.outside.length)add(n,"p","该次初审没有记录对应风险，仍需按完整规则复核。");
 const foot=add(card,"div","","foot");
 foot.append(button("← 上一条",()=>show(k-1,true),k===0),elem("small","当前筛选结果 "+(k+1)+" / "+found.length),button("下一条 →",()=>show(k+1,true),k===found.length-1));
 if(scroll&&card.getBoundingClientRect().top<0)card.scrollIntoView({block:"start"})
}
function search(){
 const num=$("idx").value.trim(),qid=$("qid").value.trim(),key=$("words").value.trim().toLowerCase(),tier=$("tier").value,flag=$("flag").value;
 found=items.filter(x=>(!num||Number(num)===x.i)&&(!qid||qid===x.qid)&&(!tier||x.tier===tier)&&(!flag||flags[flag](x))&&(!key||[x.now,x.before,x.after,x.why,...x.hist.map(h=>h.text)].join("\n").toLowerCase().includes(key)));
 const list=$("list");list.replaceChildren();
 found.forEach((x,k)=>{const b=button("第 "+x.i+" 行 · 题 "+x.qid,()=>show(k,true));add(b,"small",x.tier);list.append(b)});
 show(0);
}
$("filters").oninput=search;$("filters").onsubmit=e=>e.preventDefault();$("filters").onreset=()=>setTimeout(search,0);
$("prev").onclick=()=>show(pos-1,true);$("next").onclick=()=>show(pos+1,true);search();
</script></body></html>"""


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=R / "check01")
    print(render(parser.parse_args().folder))
