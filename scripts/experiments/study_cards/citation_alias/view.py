"""Offline display of the public records and every first citation."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from .prepare import fields, load, read, sha

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>一道题，四种编号</title>
<style>
body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#172f41;background:#f4f6f5;margin:auto;max-width:990px;padding:24px}
h1{font-size:28px;margin:0}h2{font-size:17px;margin:0 0 7px}p,small{color:#425e6f}select,button{font:inherit;padding:4px 8px;border:1px solid #bbcbcc;color:inherit;background:white;border-radius:5px;cursor:pointer}
nav,header{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between}nav{margin:20px 0}
section,article{background:white;border:1px solid #dae3e3;border-radius:7px;margin:12px 0;padding:14px 17px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.grid section{margin:0}span{display:inline-block;min-width:62px}
b{color:#006e72}.bad{color:#ae461e}article{display:grid;grid-template-columns:25% auto;align-items:center}
em{font-style:normal;font-size:20px}strong{font-weight:bold}#w{border-left:4px solid #ae461e}#g{border-left:4px solid #006e72}
@media(max-width:660px){body{padding:12px}.grid,article{display:block}.grid section{margin:8px auto}}
</style><main><header><h1>只改当前题号，先引用哪道旧题？</h1><small>开发集 · 110 人 · 440 次生成</small></header>
<p>把当前号从错题的后一号改为对题的后一号，13 人从指定错题转向指定对题，反向 0 人。每人的旧题位置保持不变。</p>
<nav><select aria-label="范围" id="filter"><option>全部 110 人</option><option>首引直接切换的 13 人</option><option>首引有变化的 20 人</option><option>只改一个词元的 71 人</option></select><button id="back">上一人</button><select id="person" aria-label="样本"></select><button id="next">下一人</button></nav>
<section><h2 id="q"></h2><div id="question"></div><small id="changes"></small></section><div class="grid" id="records"></div><div id="responses"></div>
<small>R 同时还原新旧题编号，不能单独解释为相邻效应。未引指 64 个新词元内未出现单独的方括号题号。<br>编号为显示标识，图像占位符按原样保留。仅展示回复开头，未评价整段教学。回顾错题也可能合理。</small></main>
<script>
const data=DATASET;const by=k=>document.getElementById(k),who=by('person'),filter=by('filter')
function add(p,tag,t,c=''){let el=document.createElement(tag);el.textContent=t;el.className=c;p.append(el);return el}
function list(){let id=who.value;who.replaceChildren();data.forEach((r,i)=>{if([true,r.direct,r.change,r.diffs==1][filter.selectedIndex])add(who,'option','序号 '+(i+1)+'　题 '+r.q).value=i});if([...who.options].some(x=>x.value==id))who.value=id;show()}
function show(){
const r=data[who.value];by('q').textContent='当前题 ['+r.q+']';by('question').textContent=r.question;by('changes').textContent='W、G、N 改动 '+r.diffs+' 个输入词元　·　'+(r.reverse?'交换显示':'保留原序')+'　·　其余输入词元相同'
by('records').replaceChildren()
r.history.forEach((h,i)=>{let box=add(by('records'),'section','');add(box,'b','位置 '+(i+1)+'　['+h.id+']　'+(h.ok?'答对':'答错'),h.ok?'':'bad');add(box,'div',h.title);add(box,'small','原编号 ['+h.src+']')})
by('responses').replaceChildren();Object.entries({W:'仅错题加一',G:'答对题加一',N:'两者中点',R:'真实编号'}).forEach(([k,title])=>{let a=add(by('responses'),'article','');a.id=k.toLowerCase();let l=add(a,'div','');add(l,'strong',k+'　'+title);add(l,'div','当前 ['+r.num[k]+']');let right=add(a,'div','');add(right,'em',r.texts[k]);add(right,'div',r.codes[k],r.codes[k].includes('错')?'bad':'')})
}
filter.onchange=list;who.onchange=show
function step(s){who.selectedIndex=(who.selectedIndex+s+who.length)%who.length;show()}
by('back').onclick=()=>step(-1);by('next').onclick=()=>step(1)
list();who.value='23';show()
</script></html>"""


def run(root, out):
    out.mkdir()
    msgs = read(root / "messages.jsonl")
    rows = read(root / "stats01/paired.jsonl")
    labels = {
        "good": "指定答对题",
        "wrong": "指定错题",
        "other_good": "另一道答对题",
        "other_wrong": "另一道错题",
        "none": "未引",
    }
    data = []
    for r, v in zip(rows, msgs, strict=True):
        assert r["id"] == v["id"]
        h = fields(v["prompts"]["R"])[0]
        src = fields(v["prompts"]["G"])[1]["可引用历史"]
        inv = {t: k for k, t in r["map"].items()}
        hist = []
        for line in src:
            q = line.splitlines()[0][1:-1]
            hist.append(
                {
                    "id": q,
                    "src": inv.get(q, q),
                    "ok": line.endswith("结果: 正确"),
                    "title": line.split("\n知识点:")[0]
                    .split("\n", 1)[1]
                    .replace("$$", ""),
                }
            )
        data.append(
            {
                "history": hist,
                "question": h.split("\n知识点:")[0].split("\n", 2)[2].replace("$$", ""),
                "q": r["qid"],
                "num": r["current"],
                "codes": {k: labels[r[k]["type"]] for k in "GWNR"},
                "texts": {k: r[k]["text"] for k in "GWNR"},
                "direct": r["G"]["type"] == "good" and r["W"]["type"] == "wrong",
                "change": r["G"]["back"] != r["W"]["back"],
                "reverse": r["reverse"],
                "diffs": len(r["diffs"]),
            }
        )
    assert data[23]["q"] == "2715"
    page = out / "首引对照.html"
    page.write_text(
        PAGE.replace(
            "DATASET", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        ),
        "utf8",
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",
        )
        w = browser.new_page(viewport={"width": 1060, "height": 850}, offline=True)
        w.goto(page.resolve().as_uri())
        w.screenshot(path=out / "check.png", full_page=True)
        for i, r in enumerate(data):
            w.select_option("#person", str(i))
            assert w.locator("article em").all_text_contents() == [
                r["texts"][k] for k in "WGNR"
            ]
        for j, c in enumerate((110, 13, 20, 71)):
            w.select_option("#filter", index=j)
            assert w.locator("#person option").count() == c
        browser.close()
    (out / "proof.json").write_text(
        json.dumps(
            {
                "page": sha(page),
                "code": sha(Path(__file__)),
                "responses": 440,
                "input": sha(root / "stats01/paired.jsonl"),
                "model": load(root / "full/verified.json")["hash"],
            },
            indent=2,
        ),
        "utf8",
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
