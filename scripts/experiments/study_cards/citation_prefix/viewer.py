"""Standalone local review. Only reads verified artifacts, never calls a model."""
import json
import sys
from pathlib import Path
from .effects import ALIGN, BASE, NAMES, fields, load, read, sha
from ..harness.cross_scores import vector


def dataset(p):
    results = load(p / "generated01/summary.json")
    info = read(p / "generated01/by_student.jsonl")
    scores = read(p / "model_stats01/paired.jsonl")
    cards = read(ALIGN / "panel01/inputs/dev.jsonl")
    panel = {r["i"]: r for r in read(p / "mathstats01/pairs.jsonl")}
    tree = {r["i"]: r for r in read(p / "scores01/original.jsonl")}
    reversed_tree = {r["i"]: r for r in read(p / "scores01/reverse.jsonl")}
    prefix = read(p / "guard01/dev42.jsonl")
    assert tree.keys() == reversed_tree.keys()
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
            assert tree[i]["q"] == reversed_tree[i]["q"] == q and prefix[i-1]["id"] == d["id"]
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
                if i in tree:
                    out["prob"] = tree[i][k]["success"]
                    out["rev"] = reversed_tree[i][k]["success"]
                if i in panel:
                    out["math"] = panel[i][k]
            row[k] = out
        rows.append(row)
    return rows


HTML = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>旧题引用与教学质量 · 7B 开发集</title>
<style>
*{box-sizing:border-box}body{background:#f2f4f4;color:#152f41;margin:0;font:16px/1.62 "Microsoft YaHei",sans-serif}
main{max-width:1400px;margin:auto;padding:2.4vw}h1,h2,p{margin:0 0 .55em}h1{font-size:clamp(23px,3vw,34px)}
h2{font-size:19px}small,.muted,summary{color:#506374;font-size:14px}small{letter-spacing:.1em}
nav{display:flex;gap:7px;flex-wrap:wrap;align-items:center;margin:12px 0}
select,button,input{padding:8px;font:inherit;background:white;color:#12374b;border:1px solid #aec2cb;border-radius:6px;max-width:100%}
button,select,summary{cursor:pointer}button:hover{background:#e9f2fa}button:disabled{opacity:.6}input{width:148px}
article,section,details{background:white;border:1px solid #d6dfe3;border-radius:9px;padding:16px}
details{margin:10px 0}#grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
article{border-top:4px solid #81929e}article:nth-child(2){border-top-color:#4961ac}article:nth-child(3){border-top-color:#088272}
p{overflow-wrap:anywhere;white-space:pre-wrap}.yes,.no,.info{font-size:14px;font-weight:600;color:#057461}
.no{color:#a13d15}.info{color:#4a598b}.score{font-weight:bold;font-size:21px}hr{border:0;border-top:1px solid #dce3ea}
summary{font-weight:bold}#record{margin:14px 0}article p:last-child{margin:0}#grid+div{margin-top:15px}
@media(max-width:900px){#grid{grid-template-columns:1fr}main{padding:12px}}
</style>
<main><small>PA-OPSD　/　2026.12.16　/　7B · SEED 42</small>
<h1>引用了哪道旧题，给了什么提示？</h1>
<p class="muted">固定开发集 140 人 · 92 道当前题 · 三组使用相同的原卡和预测诊断。选择一种变化，逐题核对原文。</p>
<nav><select id="filter" aria-label="筛选条件"></select><input id="search" placeholder="题号或 #序号" aria-label="查找题号或序号">
<select id="pick" aria-label="开发集学生序号"></select><button id="prev">上一人</button><button id="next">下一人</button><span id="count"></span></nav>
<div id="record"></div><div id="grid"></div>
<div class="muted">Content 显示历史、策略、连贯、理解四项等权均分，Overall 单列。缺分保留。题号检查只看方括号中的异题，引用错题也可能是合理教学。<br>
固定前文概率是从旧联合组的同一段文字续写到合格答对编号并闭合的概率，和实际回复分开看。算理复核仅覆盖 36 人，由 Codex 单人隐去组别后判读。所有筛选均为逐例排查。</div>
</main>
<script>
const data=__ROWS__, $=s=>document.getElementById(s),names={uniform:'原联合',teacher:'教师对照',evidence:'证据监督'};
function add(parent,tag,txt,cls){const el=document.createElement(tag);el.textContent=txt||'';if(cls)el.className=cls;parent.append(el);return el}
const tests=[
 ['全部',r=>true],['引用达标 · 由否到是',r=>!r.teacher.only&&r.evidence.only],
 ['引用达标 · 由是到否',r=>r.teacher.only&&!r.evidence.only],
 ['均只引答对题',r=>r.teacher.only&&r.evidence.only],
 ['新两组引用编号相同',r=>r.teacher.cited.join()==r.evidence.cited.join()],
 ['固定前文探针',r=>r.teacher.prob!=null],['算理复核',r=>r.teacher.math],
 ['证据组算理有误',r=>r.evidence.math?.label==='E'],
 ['Content 上升',r=>r.teacher.score?.[4]<r.evidence.score?.[4]],
 ['Content 下降',r=>r.teacher.score?.[4]>r.evidence.score?.[4]],
 ['新两组有缺分',r=>!r.teacher.score||!r.evidence.score]];
tests.forEach(([name,fn],j)=>$('filter').add(new Option(name+' · '+data.filter(fn).length,j)));
let rows=[];
function filter(){
 let term=$('search').value.trim();
 rows=data.filter(r=>tests[$('filter').selectedIndex][1](r)&&(!term||r.q===term||'#'+r.i===term));
 $('pick').replaceChildren(...rows.map(r=>new Option('#'+r.i+'　题 '+r.q,r.i)));show()
}
function show(){
 const k=$('pick').selectedIndex,r=rows[k],grid=$('grid'),rec=$('record');
 grid.replaceChildren();rec.replaceChildren();$('prev').disabled=k<=0;$('next').disabled=k>=rows.length-1;
 $('count').textContent=rows.length?(k+1)+' / '+rows.length:'无匹配记录';
 if(!r)return;
 let card=add(rec,'section');add(card,'p',r.head);add(card,'div',r.footer.replaceAll('\n','　'),'muted');
 if(r.prefix)add(card,'p','固定前文　'+r.prefix,'info');
 let h=add(rec,'details');add(h,'summary','查看原卡可引用历史 · '+r.history.length+' 条');
 for(const item of r.history){add(h,'hr');add(h,'p',item)}
 for(let [key,name] of Object.entries(names)){
  const z=r[key],a=add(grid,'article');add(a,'h2',name);
  add(a,'p',z.none?'无异题编号':(z.only?'仅答对':'')+(z.wrong?'含仅错 ':'')+(z.outside?'含卡外 ':'')+'　'+z.cited.map(id=>'['+id+']').join(' '),z.only?'yes':'no');
  add(a,'div',z.score?'Content '+z.score[4].toFixed(2):'Content 缺分','score');
  if(z.score)add(a,'p',['历史','策略','连贯','理解'].map((t,i)=>t+' '+z.score[i]).join(' · ')+'　Overall '+z.score[5]+(z.reused?'　同文复用':''),'muted');
  add(a,'hr');add(a,'p',z.text);if(z.cap)add(a,'p','达到 192 词元上限','no');
  if(z.prob!=null){add(a,'hr');add(a,'p','固定前文概率 · 原序 '+(100*z.prob).toFixed(2)+'%　倒序 '+(100*z.rev).toFixed(2)+'%','info');add(a,'p',z.same?'原序自由生成到达该前文':'原序自由生成的前文已变','muted')}
  if(z.math){add(a,'hr');add(a,'p','算理复核 · '+({P:'有可执行步骤，未见明确错误',E:'明确错误',U:'未能确定'})[z.math.label]+(z.math.leak?' · 直接给答案':''),z.math.label==='E'?'no':'info');add(a,'p',z.math.reason,'muted')}
 }
}
$('filter').onchange=filter;$('search').oninput=filter;$('pick').onchange=show;
for(const [id,step] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('pick').selectedIndex+=step;show()};
filter()
</script></html>"""


if __name__ == "__main__":
    p, dest = map(Path, sys.argv[1:])
    rows = dataset(p)
    data = json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c")
    dest.mkdir()
    f = dest / "引用与教学.html"
    f.write_text(HTML.replace("__ROWS__", data), "utf8")
    print(len(rows), sha(f))
