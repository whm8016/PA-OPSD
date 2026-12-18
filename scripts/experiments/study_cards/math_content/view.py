"""Portable local viewer, without raw learner IDs, absolute timestamps or external assets."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from .blind import PACK
from .compare import load, read, sha
from .exact_refs import identify

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>同一道题，下一步怎么教？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f0;color:#192e35;font:16px/1.7 "Microsoft YaHei",sans-serif}main{max-width:1110px;margin:auto;padding:28px 19px}
header,nav,.line{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px}h1{margin:0;font:700 30px/1.6 "Microsoft YaHei",sans-serif}
small,footer,summary{font-size:14px;color:#456066}select,button{font:inherit;padding:5px 10px;background:white;color:#193640;border:1px solid #b5c7c6;border-radius:5px;cursor:pointer}
nav{justify-content:flex-start;margin:18px 0}button:hover{background:#e2f3ef}section{padding:16px 20px;background:white;border:1px solid #dce4e0;border-radius:9px}
#task{border-left:5px solid #196b67}summary{cursor:pointer}details{margin-top:6px}
#pair{display:grid;margin:14px 0;grid-template-columns:1fr 1fr;gap:14px}
#pair section{min-width:0;display:flex;flex-direction:column}p,.text{white-space:pre-line;overflow-wrap:anywhere;margin:9px 0 16px}
.line strong{font:700 25px/1.2 Arial;color:#193640}.flag{font-weight:bold;color:#126664}.error{color:#a33e18}.unclear{color:#705818}
.note{padding:9px 12px;background:#e5f2ec;border-radius:4px;margin-top:9px}.digits{margin-top:auto;border-top:1px solid #dde3df;padding-top:8px;display:flex;flex-wrap:wrap;gap:15px;font-size:14px}
table{width:100%;text-align:left;border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid #e4e7e5;padding:5px}#all{overflow:auto}footer{margin:14px 0}
@media(max-width:740px){#pair{grid-template-columns:1fr}main{padding:12px}section{padding:12px}h1{font-size:24px}table{min-width:590px}}
</style><main>
<header><h1>同一道题，下一步怎么教？</h1><small>开发集摘录　36 人 · 13 题 · 288 份回复</small></header>
<nav><button id="prev">上一人</button><select aria-label="学生序号" id="who"></select><button id="next">下一人</button><select aria-label="筛选" id="filter"><option>全部学生</option><option>引用相同、有对照的 27 人</option><option>含疑义</option><option>有缺分</option></select></nav>
<section id="task"><b id="prompt"></b><div id="evidence"></div><details><summary>展开可引用的作答记录、预测诊断和策略</summary><p id="card"></p></details></section>
<div id="pair"></div><section id="all"><b>同一学生的八份原稿</b><table><thead><tr><th>训练组</th><th>数学复核</th><th>异题引用</th><th>均分</th><th>对照</th></tr></thead><tbody></tbody></table></section>
<footer>Content 取历史、策略、连贯、易懂四项均值。分数均来自已有北邮 deepseek-v4-flash 记录，三份缺分保留。<br>数学标签为单人探索性复核。未发现明确错误的回复可能不完整。只引答对题并不保证对历史的描述属实。示例没有代表性保证。</footer></main>
<script>
const data=DATASET,by=id=>document.getElementById(id),who=by('who'),f=by('filter')
const labels={error:'明确错误',unclear:'存疑',no_explicit_error:'未见明确错误'}
function add(el,tag,text='',cls=''){let x=document.createElement(tag);x.textContent=text;x.className=cls;el.append(x);return x}
let indices=[],choices=['uniform','repair']
const score=r=>r.score?r.score[4].toFixed(2):'缺分'
const refs=r=>r.refs.length?r.refs.map(x=>'['+x+']').join(' '):'未引异题'
function list(){
let old=who.value;who.replaceChildren()
indices=Object.keys(data).filter(k=>[true,data[k].exact,Object.values(data[k].arms).some(r=>r.flag=='unclear'),Object.values(data[k].arms).some(r=>!r.score)][f.selectedIndex])
indices.forEach(k=>add(who,'option','序号 '+k+'　题 '+data[k].q).value=k)
if(indices.includes(old))who.value=old
draw()}
function draw(){
const d=data[who.value],a=d.arms, pair=by('pair'),table=document.querySelector('tbody');pair.replaceChildren();table.replaceChildren()
by('prompt').textContent=d.question;by('card').textContent=d.card
const x=a[choices[0]],y=a[choices[1]]
by('evidence').textContent=(x.backed&&y.backed&&refs(x)==refs(y))?'两稿都引用了答对的旧题 '+refs(x):'两稿的异题引用分别为 '+refs(x)+' 和 '+refs(y)
function choose(j,k){if(choices[1-j]==k)choices[1-j]=choices[j];choices[j]=k;draw()}
choices.forEach((k,j)=>{
const r=a[k],el=add(pair,'section'),line=add(el,'div','','line'),sel=add(line,'select');sel.ariaLabel=j?'右侧回复':'左侧回复'
Object.entries(a).forEach(([v,b])=>add(sel,'option',b.name).value=v);sel.value=k;sel.onchange=()=>choose(j,sel.value)
add(line,'strong',score(r));let note=add(el,'div','','note');add(note,'span',labels[r.flag],'flag '+r.flag);add(note,'small',(r.backed?'　只引答对题':'　未满足引用条件')+(r.cap?'　达生成上限':''))
add(el,'p',r.text,'text');const dim=add(el,'div','','digits');['历史','策略','连贯','易懂'].forEach((t,i)=>add(dim,'span',t+' '+(r.score?r.score[i]:'—')))
})
Object.entries(a).forEach(([k,r])=>{let tr=add(table,'tr');add(tr,'td',r.name);add(tr,'td',labels[r.flag],'flag '+r.flag);add(tr,'td',refs(r));add(tr,'td',score(r));let b=add(tr,'td');['左','右'].forEach((s,j)=>{let btn=add(b,'button',s);btn.onclick=()=>choose(j,k);btn.disabled=choices[j]==k})})}
who.onchange=draw;f.onchange=list
for(let [key,step] of [['prev',-1],['next',1]])by(key).onclick=()=>{who.selectedIndex=(who.selectedIndex+step+indices.length)%indices.length;draw()}
list();who.value='129';draw()
</script></html>"""


def run(root, out):
    out.mkdir()
    source = root / "panel01/responses.jsonl"
    assert sha(source) == load(root / "stats01/summary.json")["input"]
    names = {
        "uniform": "联合 42",
        "repair": "修订示范 42",
        "paired": "修订＋换序 42",
        "sft420": "继续 SFT 42",
        "joint314": "联合 314",
        "sft314": "继续 SFT 314",
        "shuffled_sft314": "随机换序 SFT 314",
        "shuffled_consistent314": "换序一致性 314",
    }
    pub = read(PACK / "public.jsonl")
    exact = {r["i"] for r in read(root / "exact02/all.jsonl")}
    assert len(exact) == 27
    data = {}
    for r in read(source):
        i = r["i"]
        assert r["id"] == pub[i - 1]["id"]
        question, tmp = pub[i - 1]["public"][1]["content"].split("学情记录\n")
        raw, extra = tmp.split("\n预测诊断：")
        card = [
            v.split("\n知识点:")[0] + "　" + v.splitlines()[-1]
            for v in json.loads(raw)["可引用历史"]
        ]
        rec = data.setdefault(
            i,
            {
                "q": r["qid"],
                "question": question.split("\n知识点:")[0]
                .replace("当前题\n", "")
                .replace("$$", ""),
                "card": (
                    "\n\n".join(card) + "\n\n预测诊断：" + extra.split("\n请直接")[0]
                ).replace("$$", ""),
                "exact": i in exact,
                "arms": {},
            },
        )
        rec["arms"][r["arm"]] = {
            **{k: r[k] for k in ["flag", "cap", "text", "score", "backed"]},
            "refs": identify(r),
            "name": names[r["arm"]],
        }
    assert len(data) == 36 and all(len(z["arms"]) == 8 for z in data.values())
    page = out / "逐人对照.html"
    page.write_text(
        PAGE.replace(
            "DATASET", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        ),
        "utf8",
    )
    with sync_playwright() as p:
        b = p.chromium.launch(
            executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
            headless=True,
        )
        w = b.new_page(viewport={"width": 1160, "height": 840}, offline=True)
        errors = []
        w.on("pageerror", lambda e: errors.append(str(e)))
        w.goto(page.resolve().as_uri())
        assert w.locator(".text").all_text_contents() == [
            data[129]["arms"][k]["text"] for k in ["uniform", "repair"]
        ]
        w.screenshot(path=out / "desktop.png")
        for i, d in data.items():
            w.select_option("#who", str(i))
            assert w.locator("tbody tr").count() == 8
            for k, r in d["arms"].items():
                w.select_option("#pair select >> nth=0", k)
                assert w.locator(".text").first.text_content() == r["text"]
        w.select_option("#filter", index=1)
        assert w.locator("#who option").count() == 27
        w.set_viewport_size({"width": 385, "height": 805})
        w.click("#next")
        assert w.evaluate("document.documentElement.scrollWidth") <= 385 and not errors
        b.close()
    (out / "checked.json").write_text(
        json.dumps(
            {
                "html": sha(page),
                "script": sha(Path(__file__)),
                "input": sha(source),
                "texts": 288,
                "errors": errors,
            },
            indent=2,
        ),
        "utf8",
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
