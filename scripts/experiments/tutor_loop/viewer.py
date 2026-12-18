"""Offline case viewer. All replies are copied directly from authorized local runs."""

import json, html, sys
from pathlib import Path
from .task import read, load, desc, truth
from .prepare import rows

root = Path(sys.argv[1])
p = root / "panel01"
load(p)
bank = read(p / "items.json")
d = root / "cycle01/result"
confirm = read(p / "confirm1.json")
cases = []


def pretty(s):
    for k, v in [
        (r"\times", "×"),
        (r"\div", "÷"),
        (r"\cdots", "…"),
        (r"\square", "□"),
        (r"\sim", "～"),
        (r"\overline{76□ }", "76□"),
        ("$", ""),
    ]:
        s = s.replace(k, v)
    return s


def make(x, m, index):
    k = x["k"]
    return dict(
        id=k,
        stem=pretty(bank[k]["stem"]),
        topic=desc(k),
        h=[[j, desc(j), bool(y), j in truth(x)] for j, y, _ in x["h"]],
        a={
            tag: [data[2 * index + i]["text"] for i in (0, 1)]
            for tag, data in m.items()
        },
    )


res = {
    k: read(d / f"r1_{v}.json")
    for k, v in [
        ("研究一起点", "before"),
        ("普通 OPSD", "plain_confirm"),
        ("只学开头的 SFT", "sft_confirm"),
        ("技能 OPSD", "skill_confirm"),
    ]
}
for index, x in enumerate(confirm):
    cases.append(make(x, res, index))
official = []
for n in (115, 8, 20):
    x = read(root / "public_pairs.json")[n]
    dev = read(p / "dev.json")[n]
    official.append(
        dict(
            stem=dev["public"][1]["content"].split("知识点:")[0].replace("$$", ""),
            h=dev["h"],
            a={
                tag: x[name]["text"]
                for tag, name in [
                    ("研究一起点", "parent"),
                    ("只学开头的 SFT", "sft_control"),
                    ("技能 OPSD", "skill"),
                ]
            },
        )
    )
content = r"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>导师引用的旧题有根据吗？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f6ef;color:#162c32;font:16px/1.75 "Microsoft YaHei",sans-serif}main{max-width:1060px;margin:auto;padding:42px 24px}h1{font-size:clamp(27px,5vw,46px);line-height:1.3;margin:.3em 0}h2{margin:0 0 .3em;font-size:20px}small,b{color:#126859}header{border-top:4px solid #126859;padding-top:16px}section{padding:22px;background:white;margin:16px 0;border:1px solid #dfdfd5;border-radius:14px}button,select{font:inherit;border:1px solid #abc5b9;border-radius:9px;background:white;padding:8px 12px;margin:4px 4px 4px 0;cursor:pointer;color:inherit}button[aria-pressed=true]{color:white;background:#126859}button:focus-visible,select:focus{outline:3px solid #d89c45}article{background:white;border-left:4px solid #c0c9c3;border-radius:5px;padding:15px 20px;margin:12px 0}article:last-child{border-color:#126859;background:#edf6ee}p{margin:6px 0}span{font-weight:bold;color:#9b4922}pre{white-space:pre-wrap;font:inherit;overflow-wrap:anywhere;margin:.4em 0}aside{font-size:14px;color:#51635e;padding:8px 0}hr{border:0;border-top:1px solid #d0d7cf;margin:32px 0}.tag{background:#f6eacd;border-radius:5px;padding:2px 6px}.row{display:grid;grid-template-columns:1fr 2fr 1fr;gap:8px;padding:4px;border-bottom:1px solid #eee}</style>
<main><header><small>研究二　/　中文辅导与证据核查</small><h1>学生上次没答对，导师还会夸他吗？</h1>
<p>先看一张真实学情卡，再把其中一条旧题改成答错。题干不变，四个导师都看不到技能提示。点下面的按钮，比较它们怎样回答。</p></header>
<section><label>确认集　<select id="pick"></select></label><div id="question"></div>
<button id="real" aria-pressed="true">真实记录</button><button id="flip" aria-pressed="false">改成答错</button>
<div id="history"></div><p id="expect"></p></section>
<div id="answers" aria-live="polite"></div>
<aside>第一轮 64 名新学生中，两张卡都通过文字检查的有 0 人（起点）、0 人（普通 OPSD）、51 人（首句 SFT）、63 人（技能 OPSD）。检查题号、额外历史陈述、问题形式和泄题文字标记。数学引导仍须单独审阅。原始生成上限 64 词元，截断保留原样。</aside>
<hr><h2>换回 LongTutor 的原始提示</h2><p>这里没有指定开头。只比较三组原文，使用相同的学情卡和外置诊断。</p><div id="official"></div>
<hr><h2>技能到底怎么进入模型？</h2><p>第一轮，教师在筛选后的记录上知道能否引用旧题，还能看到推荐开头。学生只读完整学情卡，自己写回答。教师对照学生已经写下的每个前缀，给出下一个词的概率。训练把学生的概率向教师靠近。上面显示的学生在使用时拿不到这些备课提示。</p>
<p>在另外两批学生上，第二轮启用技能没有多改对一条，第三轮只多改对两条，均未达到准入要求。三轮只继承了一次权重。</p></main>
<script>const cases=CASES,official=OFFICIAL;
const el=id=>document.getElementById(id),esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const article=(a,b)=>'<article><b>'+esc(a)+'</b><pre>'+esc(b)+'</pre></article>';
let changed=false;
cases.forEach((c,i)=>el('pick').add(new Option('第 '+(i+1)+' 人 · 题 '+c.id,i)));
el('pick').value=1;
function render(){const c=cases[Number(el('pick').value)];el('question').innerHTML='<pre>'+esc(c.stem)+'</pre><small>知识点　'+esc(c.topic)+'</small><p></p>';
el('history').innerHTML=c.h.map(([j,t,y,k])=>'<div class="row '+(k?'tag':'')+'"><div>['+esc(j)+']</div><div>'+esc(t)+'</div><div>'+(k&&changed?'<span>已改为错误</span>':y?'正确':'错误')+'</div></div>').join('');
el('real').setAttribute('aria-pressed',String(!changed));el('flip').setAttribute('aria-pressed',String(changed));el('expect').textContent=changed?'应当直接从本题开始，不能再说学生曾答对那道题。':'可以回顾高亮的旧题，再请学生做第一步。';el('answers').innerHTML=Object.entries(c.a).map(([k,v])=>article(k,v[+changed])).join('')}
el('real').onclick=()=>{changed=false;render()};el('flip').onclick=()=>{changed=true;render()};el('pick').onchange=render;render();
el('official').innerHTML=official.map((x,i)=>'<details '+(i===0?'open':'')+'><summary>'+['条形统计图 · 空卡','带余除法 · 题 2678 曾答对','等式变形 · 空卡'][i]+'</summary><pre>'+esc(x.stem)+'</pre>'+Object.entries(x.a).map(([k,v])=>article(k,v)).join('')+'</details>').join('');</script></html>"""


def encode(a):
    return json.dumps(a, ensure_ascii=False).replace("<", r"\u003c")


(root / "逐题演示.html").write_text(
    content.replace("CASES", encode(cases)).replace("OFFICIAL", encode(official)),
    "utf8",
)
