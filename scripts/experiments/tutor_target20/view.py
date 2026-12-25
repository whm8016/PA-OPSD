"""Self-contained offline lookup. Includes the complete CE texts, never a generated answer."""

from collections import defaultdict
from html import escape

from ..dk_teacher128 import header, rows
from .__main__ import JOBS

STYLE = """
:root{font-family:system-ui,"Microsoft Yahei",sans-serif;line-height:1.63;color:#1b3040;background:#eef2f3;--teal:#076960}
body{margin:0}main{max-width:1160px;margin:auto;padding:24px}
h1{font-size:26px;letter-spacing:.02em;margin:0}h2{font-size:19px;margin:0 0 10px}h3{font-size:16px;margin:10px 0}p{margin:6px 0}
.sub{font-size:14px;color:#42586a}.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}
section{background:white;border:1px solid #d6dfe2;border-radius:12px;padding:16px 19px;margin-top:16px;min-width:0}
.question{background:#163447;border:none;color:white}.question p{color:#deebe9}
pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;margin:0}
nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;position:sticky;top:0;background:#eef2f3;padding:12px 0;z-index:1;border-bottom:1px solid #bacbd2}
select,input,button{font:inherit;padding:5px 10px;border:1px solid #9fbbb8;border-radius:8px;background:white;color:#18374a;max-width:100%}
button{cursor:pointer}button:disabled{opacity:.45;cursor:default}#count{margin-left:auto;color:var(--teal);font-weight:700}
input{max-width:170px}.badge{background:#e1f3ef;color:#12584c;border-radius:6px;padding:3px 7px}.E,.w{background:#ffe6e0;color:#8a281c}.U,.D,.f,.c{background:#fff1c9;color:#754800}
mark{background:#fbebae;color:#212e35}.judge{border-left:3px solid #16756b;padding:2px 12px;margin:15px 0;background:#f5f8f8}
details{border-top:1px solid #e3e8e9;padding-top:6px;margin-top:9px}summary{cursor:pointer;color:#185b65}blockquote{margin:9px 0;padding:9px 12px;background:#fff6df}
small{color:#526979} [hidden]{display:none!important}
@media(max-width:760px){main{padding:12px}.grid{display:block}section{padding:14px}nav{position:static}#count{margin-left:0}}
"""
JS = """
const cards=Array.from(document.querySelectorAll('article'));
const el=id=>document.getElementById(id);
let selected=[],pos=0;
function show(i){
 pos=Math.min(Math.max(0,i),Math.max(0,selected.length-1));
 cards.forEach(x=>x.hidden=x!==selected[pos]);
 el('count').textContent=selected.length?String(pos+1)+' / '+selected.length:'无匹配';
 el('prev').disabled=pos===0;
 el('next').disabled=pos+1>=selected.length;
 el('empty').hidden=selected.length>0;
 el('jump').selectedIndex=selected.length?pos:-1;
}
function choose(){
 const criterion=el('filter').value;
 const target=el('find').value.trim();
 selected=cards.filter(x=>(!criterion||x.dataset.tags.split(' ').includes(criterion))&&(!target||[x.dataset.i,x.dataset.q].includes(target)));
 el('jump').replaceChildren(...selected.map(x=>new Option('第 '+x.dataset.i+' 人 · 题 '+x.dataset.q,x.dataset.i)));
 show(0);
}
el('prev').onclick=()=>show(pos-1);
el('next').onclick=()=>show(pos+1);
el('jump').onchange=()=>show(el('jump').selectedIndex);
el('filter').onchange=choose;
el('find').oninput=choose;
el('reset').onclick=()=>{el('find').value='';el('filter').value='';choose()};
choose();
"""
MAIN = {"E": "明确数学错", "D": "已给全答", "U": "不定", "P": "可继续"}
REV = {"n": "未报答", "c": "完整报对", "f": "部分报对", "w": "报错答"}


def marked(text, quote):
    assert quote in text and quote
    p = text.index(quote)
    return (
        escape(text[:p])
        + "<mark>"
        + escape(quote)
        + "</mark>"
        + escape(text[p + len(quote) :])
    )


def column(x, side):
    z = x[side]
    lab = z["label"]
    title = (
        "原稿 · Continue / A"
        if side == "old"
        else ("换入示范 · Demo / B" if x["replaced"] else "回退原稿 · Demo / B")
    )
    h = "<section><h2>" + title + "</h2>"
    if lab:
        m = lab["main"]
        r = lab["disclosure"]
        h += f'<span class="badge {m}">{m} {MAIN[m]}</span> <span class="badge {r}">{REV[r]}</span>'
        h += f'<p class="sub">匿名卡 {lab["j"]} · {z["tokens_with_eos"]} 个词元，含结束符</p>'
        h += "<pre>" + marked(z["text"], lab["excerpt"]) + "</pre>"
        h += '<div class="judge">' + escape(lab["reason"]) + "</div>"
        b = z["excerpt_position"]
        h += f"<small>高亮片段在联合训练 CE 第 {b['first']}–{b['last']} 个词元，均有直接梯度。</small>"
    else:
        h += (
            '<p class="sub">含图，数学与代答未判</p><pre>'
            + escape(z["text"])
            + "</pre>"
        )
    return h + "</section>"


def report(dest, s, bind, cases):
    by = defaultdict(list)
    for a in cases:
        by[a["i"]].append(a)
    fit = rows(JOBS["continue"] / "payload/fit.jsonl")
    items = []
    for x, p in zip(bind, fit, strict=True):
        assert x["id"] == p["id"]
        i = x["i"]
        q = x["q"]
        sample = "替换" if x["replaced"] else "回退"
        tags = [
            "replaced" if x["replaced"] else "fallback",
            "text" if x["text_only"] else "image",
        ]
        if i in by:
            tags.append("extra")
        if x["text_only"]:
            for a in ("old", "new"):
                tags.append(a + x[a]["code"][0])
                if x[a]["metrics"]["disclosed"]:
                    tags.append(a + "Any")
                if x[a]["metrics"]["full"]:
                    tags.append(a + "Full")
            if x["old"]["code"] != x["new"]["code"]:
                tags.append("change")
        info = header(p).split("\n知识点: ")[0].split("\n", 2)[2]
        top = f'<article data-i="{i}" data-q="{escape(q)}" data-tags="{" ".join(tags)}" hidden><section class="question"><h2>第 {i} 人 · 题 {escape(q)} · {sample} · 第 {x["step"]} 步</h2><pre>{escape(info)}</pre>'
        if x["text_only"]:
            top += "<p>独立验算　" + escape(x["calculation"]) + "</p>"
        else:
            top += "<p>图像未提供，按原位保留。下方展示训练目标原文。</p>"
        h = (
            top
            + '</section><div class="grid">'
            + column(x, "old")
            + column(x, "new")
            + "</div>"
        )
        if i in by:
            h += "<section><h2>补充观察</h2>"
            for a in by[i]:
                b = a["span"]
                name = "原稿" if a["side"] == "old" else "Demo / B"
                h += f"<h3>{name} · {escape(a['title'])}</h3><blockquote>{escape(b['quote'])}</blockquote><p>{escape(a['reason'])}</p>"
                h += f'<p class="sub">CE 第 {b["first"]}–{b["last"]} 个位置 · {b["n"]} 个词元</p>'
                if a["visible"]:
                    h += (
                        "<details><summary>查看可见的旧题原文和作答结果</summary><pre>"
                        + escape(a["visible"])
                        + "</pre></details>"
                    )
            h += "</section>"
        items.append(h + "</article>")
    assert len(items) == 128
    filters = [
        ("", "所有训练目标"),
        ("replaced", "替换稿"),
        ("fallback", "回退稿"),
        ("text", "无图已审"),
        ("image", "含图未判"),
        ("oldE", "原稿明确错"),
        ("newE", "Demo / B 明确错"),
        ("oldU", "原稿不定"),
        ("newU", "Demo / B 不定"),
        ("oldAny", "原稿有代答"),
        ("newAny", "Demo / B 有代答"),
        ("oldFull", "原稿报全答"),
        ("newFull", "Demo / B 报全答"),
        ("change", "两维标签有变化"),
        ("extra", "补充观察"),
    ]
    options = "".join(
        f'<option value="{t}">{escape(display)}</option>' for t, display in filters
    )
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>训练参考稿逐人核对</title><style>{STYLE}</style></head>
 <body><main><h1>训练参考稿逐人核对</h1>
 <p>128 人 · 115 份替换 · 13 份回退 · 82 人无图可判 · 46 人需图未判</p>
 <p class="sub">两列显示真实参与训练的参考正文。数学判定只看当前题，旧题问题另附说明。序号从 1 开始。联合训练词元位置只计 CE 正文与结束符。学生是否学会不在本页判断范围。</p>
 <nav><select id="filter" aria-label="筛选">{options}</select><input id="find" type="search" placeholder="序号或题号，精确匹配" aria-label="按人或题查找"><button id="reset">重置</button><button id="prev">上一人</button><select id="jump" aria-label="跳转到学生"></select><button id="next">下一人</button><span id="count"></span></nav>
 <section id="empty" hidden>没有符合条件的记录，可重置后再次选择。</section>{"".join(items)}
 </main><script>{JS}</script></body></html>"""
    with (dest / "训练参考稿逐人核对.html").open("x", encoding="utf8") as f:
        f.write(html)
