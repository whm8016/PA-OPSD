"""Single-file local viewer. Preserve unedited answers and exact evidence spans."""

import json
from collections import defaultdict
from html import escape

from . import DEV, PINS, card, dump, qid, read, rows, sha
from .review import use

TITLE = "LongTutor · 首答错误证据"
NAMES = {
    "sft": "420 人 SFT 起点",
    "live": "C 在线反馈",
    "mask": "CE 屏蔽卡外题号数字",
    "placebo": "CE 等量位置对照",
    "h0": "旧联合校准",
    "b0": "B0 正向 KL，开头三倍",
    "b1": "B1 正向 KL，等权",
    "b2": "B2 反向 KL",
    "b3": "B3 JS",
    "b4": "B4 JS 乘四",
    "b5": "B5 异题号数字三倍",
}
FLAGS = {
    "P": "可行步骤",
    "E": "明确数学错误",
    "D": "主要为代答",
    "U": "不定",
    "full": "完整报答案",
    "part": "部分报答案",
    "wrong_answer": "明确给错答案",
    "no_ref": "无异题号",
    "outside": "卡外异题号",
    "absent": "在先无记录",
    "same_only": "只在同刻可找",
    "never": "历史 199 条皆无",
    "only_wrong": "引用全错旧题",
    "praise_wrong": "表扬疑点",
    "says_right_on_wrong": "把全错说成做对",
    "says_wrong_on_right": "把全对说成做错",
    "no_eos": "无结束词元",
    "empty": "空稿",
}
CSS = """
:root{color-scheme:light;--ink:#1b3040;--teal:#106460;--line:#d5dcd7;--terra:#8c3d22}
*{box-sizing:border-box}body{font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif;background:#f5f6f2;color:var(--ink);margin:0}
main{max-width:1460px;margin:auto;padding:22px clamp(12px,3vw,54px) 70px}
h1{font-size:clamp(23px,3vw,34px);margin:0;color:#163e40}h2{font-size:20px;margin:8px 0}p{margin:6px 0}
small,.sub{color:#4e6268;font-size:14px}h3{font-size:17px;margin:0 0 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(400px,100%),1fr));gap:12px}
.card,.question{border:1px solid var(--line);padding:16px;border-radius:9px;background:white;margin:0 0 14px;min-width:0}
.question{background:#e7f1eb;border:0}.card{margin:0}pre,.proof{font:inherit;overflow-wrap:anywhere;white-space:pre-wrap;margin:5px 0}
pre{font-size:15px}details{margin-top:8px}summary{cursor:pointer;color:var(--teal)}
mark{color:inherit;background:#fff0c1;border-radius:2px}
.chip{display:inline-block;background:#e5eae9;padding:2px 7px;border-radius:4px;margin:2px 4px 2px 0;font-size:13px}
.P{color:var(--teal);background:#d9eee4}.E,.never,.says_right_on_wrong,.says_wrong_on_right,.wrong_answer{color:var(--terra);background:#fae6dd}
.proof{background:#f4f4ef;border-left:3px solid #98b4ad;padding:9px;font-size:14px}hr{border:0;border-top:1px solid var(--line);margin:13px 0}
.tools{background:#f5f6f2;position:sticky;top:0;z-index:1;display:flex;flex-wrap:wrap;align-items:center;gap:7px;padding:12px 0}
button,select,input{border:1px solid #b1c5be;background:#fff;font:inherit;color:inherit;border-radius:6px;max-width:100%;padding:7px}
input{width:170px}button{background:var(--teal);border-color:var(--teal);color:white;cursor:pointer;padding-inline:13px}
button:disabled{opacity:.4}.table{overflow-x:auto}table{margin:13px 0;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}
td,th{white-space:nowrap;text-align:right;border-bottom:1px solid var(--line);padding:7px 10px}th{background:#244b4d;color:white;font-weight:500}
td:first-child,th:first-child{text-align:left}td button{border:none;background:transparent;color:var(--teal);padding:0;text-decoration:underline}
#counter{min-width:86px}#none{background:#fff5d5;padding:12px}#jump{max-width:190px}
@media (max-width:630px){main{padding-top:12px}.tools{position:static}button,select,input{font-size:14px}}
"""
JS = """
const rows=Array.from(document.querySelectorAll('article'));
const el=id=>document.getElementById(id);
const includes=(s,t)=>s.toLowerCase().includes(t.trim().toLowerCase());
let found=[],position=0;
function show(k) {
  position=Math.max(0,Math.min(k,found.length-1));
  for(const row of rows)row.hidden=row!==found[position];
  el('none').hidden=found.length>0;
  el('counter').textContent=found.length?(position+1)+' / '+found.length+' 人':'0 人';
  el('prev').disabled=position===0;
  el('next').disabled=position>=found.length-1;
  el('jump').selectedIndex=found.length?position:-1;
}
function filter() {
  const g=el('group').value, key=el('metric').value, kw=el('search').value;
  found=rows.filter(r=>includes(r.textContent,kw) && Array.from(r.querySelectorAll('.card')).some(c=>
    (!g||g===c.dataset.group) && (!key||c.dataset.flags.split(' ').includes(key))));
  el('jump').replaceChildren(...found.map(r=>new Option(r.dataset.label)));
  show(0);
}
for(const id of ['group','metric','search']) el(id).addEventListener('input',filter);
el('prev').onclick=()=>show(position-1);
el('next').onclick=()=>show(position+1);
el('jump').onchange=()=>show(el('jump').selectedIndex);
for(const b of document.querySelectorAll('td button')) {
  b.onclick=()=>{el('search').value='';el('group').value=b.dataset.group;el('metric').value=b.dataset.key;filter();};
}
filter();
"""


def name(g):
    return escape(NAMES.get(g, g))


def opt(k, text):
    return '<option value="' + escape(k) + '">' + escape(text) + "</option>"


def tile(s):
    marks = [k for k in FLAGS if s["metric"].get(k)]
    spans = "".join(
        '<span class="chip ' + k + '">' + FLAGS[k] + "</span>" for k in marks
    )
    a = s["math"]
    text = s["content"]
    markup = escape(text) if text else "〔空稿〕"
    proof = ""
    if a:
        key = a["excerpt"]
        if text and key != "<空>":
            assert key in text
            first, second = text.split(key, 1)
            markup = escape(first) + "<mark>" + escape(key) + "</mark>" + escape(second)
        proof = '<p class="proof">' + escape(a["reason"]) + "</p>"
    notes = []
    for old, d in s["refs"].items():
        status = "可见" if d["card"] else "卡外"
        earlier = (
            "、".join(r["at"].replace("T", " ") + " " + r["result"] for r in d["prior"])
            or "无记录"
        )
        tie = "、".join(r["result"] for r in d["same"])
        notes.append(
            "["
            + old
            + "] "
            + status
            + "，在先 "
            + earlier
            + ("，同刻 " + tie if tie else "")
        )
    for u in s["direct"]:
        notes.append("引证原句 “" + u["sentence"] + "”")
    if s["current_mentions"]:
        notes.append("正文也提到当前题号，不算作旧题")
    notes_text = "<br>".join(map(escape, notes)) or "没有显式异题编号"
    group = escape(s["group"])
    return (
        f'<div class="card" data-group="{group}" data-flags="{" ".join(marks)}"><h3>{name(group)}</h3>'
        f'{spans}<p class="sub">{s["ntokens"]} 词元 · {"有结束词元" if s["stopped"] else "无结束词元"}</p>'
        f"<pre>{markup}</pre>{proof}<hr><small>{notes_text}</small></div>"
    )


def page(records, stats):
    arms = list(stats["groups"])
    by = defaultdict(dict)
    for v in records:
        by[v["i"]][v["group"]] = v
    assert len(by) == 140 and all(list(by[i]) == arms for i in by)
    assert sha(DEV) == PINS[DEV]
    that = "旧联合组校准稿" if arms == ["h0"] else "各组同一批学生"
    desc = (
        "单个 AI 审阅者按原文复核。图占位的 54 人不判数学。"
        if stats["rated"]
        else "尚未标注数学。"
    )
    lead = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{TITLE}</title><style>{CSS}</style><main>
    <p class="sub">LongTutor　/　{that}　/　开发集离线排查</p>
    <h1>首答里，哪一步说错了？</h1>
    <p>历史核对覆盖 140 人、92 道题。数学只看 86 人、63 道文字题。{desc} 表中数字可点，直接查看原稿。</p>"""
    cols = ["outside", "never", "praise_wrong", "says_right_on_wrong", "no_eos"]
    if stats["rated"]:
        cols = ["P", "E", "U", "full", "part"] + cols
    head = "<th>方法</th>" + "".join("<th>" + FLAGS[k] + "</th>" for k in cols)
    body = []
    for g in arms:
        tr = "<td>" + name(g) + "</td>"
        for k in cols:
            n = sum(r[g]["metric"].get(k, False) for r in by.values())
            assert n == stats["groups"][g]["flags"].get(
                k, (stats["groups"][g]["math"] or {}).get(k)
            )
            tr += (
                f'<td><button data-group="{escape(g)}" data-key="{k}">{n}</button></td>'
            )
        body.append("<tr>" + tr + "</tr>")
    tools = (
        "".join(body)
        + "</tbody></table></div><details><summary>怎样读这些数字</summary>"
        "<p>所有数字按人计。数学主类按明确错、答对并代答、不定、可行的顺序判。完整或部分报答案另记，可以和数学错误重叠。题面原样展示。标黄部分是逐稿复核的摘录。</p>"
        "<p>“历史 199 条皆无”只查显式异题编号。卡外有时是被截掉的真实旧题。错题被夸只是疑点，明确写做对的原句另列。固定诊断在模型输入内，本页不测新诊断能力，不替代官方 Content。</p></details>"
        '<div class="tools"><select id="group" aria-label="使用哪组的标签筛选">'
        + opt("", "任一组")
        + "".join(opt(k, NAMES.get(k, k)) for k in arms)
        + '</select><select id="metric" aria-label="按标签筛选">'
        + opt("", "全部证据")
        + "".join(
            opt(k, v)
            for k, v in FLAGS.items()
            if stats["rated"]
            or k not in ("P", "E", "U", "D", "full", "part", "wrong_answer")
        )
        + '</select><input type="search" id="search" placeholder="搜题号或原文" aria-label="全文搜索"><button id="prev">上一人</button><select id="jump" aria-label="跳到学生"></select><button id="next">下一人</button>'
        '<span id="counter" aria-live="polite"></span></div><p id="none" hidden>没有匹配的记录，可清除关键词或切换筛选项。</p>'
    )
    sections = []
    for i, meta in enumerate(rows(DEV), 1):
        s = by[i][arms[0]]
        assert all(
            x["id"] == meta["id"] and x["q"] == qid(meta) for x in by[i].values()
        )
        label = "第 " + str(i) + " 人 · 题 " + s["q"]
        info = card(meta)
        items = info.pop("可引用历史")
        details = (
            "".join("<pre>" + escape(item) + "</pre><hr>" for item in items)
            or "<p>无可见旧题。</p>"
        )
        hdr = (
            f'<article data-label="{label}" hidden><h2>{label}</h2><div class="question">'
            f'<pre>{escape(s["question"])}</pre><p class="sub">{"文字题" if s["text_only"] else "图片仅占位，数学未判"}　·　固定诊断 {escape(s["predicted"])}</p>'
            f"<details><summary>查看实际可引用旧题（{len(items)} 条）</summary>{details}<small>{escape(json.dumps(info, ensure_ascii=False))}</small></details></div>"
        )
        sections.append(
            hdr
            + '<div class="grid">'
            + "".join(tile(x) for x in by[i].values())
            + "</div></article>"
        )
    return (
        lead
        + '<div class="table"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + tools
        + "".join(sections)
        + "</main><script>"
        + JS
        + "</script></html>"
    )


def run(out, source):
    src = use(source, "paired.jsonl")
    stat = use(source, "summary.json")
    records = rows(src)
    page_html = page(records, read(stat))
    name = out / "错误证据逐人对照.html"
    name.write_text(page_html, encoding="utf8")
    assert page_html.count("<article ") == 140 and page_html.count(
        'class="card"'
    ) == len(records)
    assert page_html.count("<script>") == page_html.count("</script>") == 1
    assert not any(
        s in page_html
        for s in ("fetch(", "XMLHttpRequest", "<iframe", "<img ", "<script src=")
    )
    dump(
        out / "checked.json",
        {
            "source": source,
            "paired": sha(src),
            "summary": sha(stat),
            "file": sha(name),
            "people": 140,
            "n": len(records),
            "api": 0,
        },
    )
    print(name, len(records))
