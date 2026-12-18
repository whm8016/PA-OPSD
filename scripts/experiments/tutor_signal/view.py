"""Stand-alone viewer. No network, labels never affect the preceding training steps."""
import sys,html
from pathlib import Path
from collections import Counter
from .score import rows,load,dump,digest

NAMES=dict(base='原联合 42',ce='只学修正 CE',fixed='冻结选错',live='逐轮选错',both='两错各半',cal='概率校准',scale='等 KL 缩放')
TAGS=dict(E='数学错',ED='数学错，且报答案',U='未判明',UD='未判明，且报答案',P='有效引导',PD='有步骤，但报答案')
def esc(s):return html.escape(str(s))
def run(out):
    out.mkdir()
    root=out.parent
    status=rows(root/'audit01/status.jsonl');data=rows(root/'pool01/panel.jsonl')
    plans={r['i']:r for r in rows(root/'check01/edits.jsonl')}
    counts=Counter(x['type'] for x in status)
    options=''.join(f'<option value="{k}">{k} · {v}</option>' for k,v in counts.items())
    pages=''
    for r,s in zip(data,status,strict=True):
        i=r['i'];assert i==s['i']
        q=r['q'];c=r['candidates'];sel=s['selected']
        title=f"第 {i} 人　题 {q}　{s['type']}"
        cards=''
        for k in dict.fromkeys(['base',sel,*s['good'],*c]):
            x=c[k];label=TAGS[x['tag']]
            badge='选稿器选中' if k==sel else ''
            cite='有卡外编号' if x['outside'] else '只引用答对题' if x['correct'] else '未引或含错题'
            grade='good' if x['tag']=='P' else 'bad' if x['tag'].startswith('E') else ''
            cards+=f"""<article class="{'picked' if k==sel else ''}"><b>{NAMES[k]}</b> <em>{badge}</em>
<div class="{grade}">{label} · {cite}</div><p>{esc(x['text'])}</p>
<footer>复核依据　{esc(x['why'])}<br>选稿分数 {x['scores']['live']:.4f}　生成 {x['tokens']} 词元</footer></article>"""
        start=[0]+r['ends'];z=s['suspect']
        sentence=c['base']['text'][start[z-1]:start[z]]
        hint=f"旧标第 {s['old_label']} 句　人工改动涉及第 {', '.join(map(str,plans[i]['edited']))} 句" if i in plans else '旧标未发现明确数学错'
        pages+=f"""<section data-id="{i}" data-q="{q}" data-kind="{s['type']}" {'hidden' if i!=52 else ''}>
<h2>{title}</h2><details><summary>查看当时模型能看见的题目和学生记录</summary><p>{esc(r['public'])}</p></details>
<p class="stem">{esc(r['public'].split('知识点:')[0])}</p><details><summary>逐轮增量最怀疑第 {z} 句　{hint}</summary>
<p>{esc(sentence)}</p>此处按条件分数变化定位，可能与真实错误不同。下方选稿器独立训练。</details>
<div class="cards">{cards}</div></section>"""
    doc='''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LongTutor · 同一个学生的七份讲解</title>
<style>body{margin:auto;max-width:1120px;padding:3vw;background:#f4f5f4;color:#203445;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:clamp(24px,4vw,38px);line-height:1.3}h2{font-size:21px}
small,footer{color:#506277}nav{display:flex;gap:9px;flex-wrap:wrap;position:sticky;top:0;background:#f4f5f4;padding:10px 0;border-bottom:2px solid #55707f}
select,button,input{border:1px solid #94a5a8;border-radius:5px;background:white;padding:7px;font:inherit;max-width:100%}button,summary{cursor:pointer;color:#125b7e}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(410px,100%),1fr));gap:16px;margin-top:16px}
article,.stem{border:1px solid #c4d1d6;border-radius:9px;padding:17px;background:white;overflow-wrap:anywhere}p{white-space:pre-wrap;overflow-wrap:anywhere}
.picked{border:2px solid #215678;padding:16px}footer{font-size:14px;border-top:1px solid #dce4e6;padding-top:9px}
em{color:#215678;font-style:normal;font-size:14px}.good{color:#006857}.bad{color:#a83418}details{margin:10px 0}details p{background:#fff;padding:12px}
</style><small>LONGTUTOR　/　2026.12.16　/　开发集，无图 86 人，63 道当前题</small>
<h1>同一个学生，七份讲解里能挑对吗？</h1>
<div>原联合 42 有 43 份有效。逐轮训练的选稿器改好 14 份，换坏 23 份，最后保住 34 份。事后用标签选的上限是 76 份。</div>
<small>有效要求有实质步骤、未见明确数学错、未直接报答案。单人盲复核，引用另计。蓝框为选稿器的决定。分数仅用于排序，不能当作正确率。</small>
<nav><select id="kind"><option value="">全部 86 人</option>'''+options+'''</select><input type="search" id="search" size="12" placeholder="序号或题号" aria-label="输入完整序号或题号"><button id="prev">上一人</button><select id="who" aria-label="选择记录"></select><button id="next">下一人</button></nav>
<div id="empty" hidden>没有匹配的记录，请清空筛选条件。</div>'''+pages+'''
<script>
const el=id=>document.getElementById(id),all=Array.from(document.querySelectorAll("section"));let list=[];
function show(id){all.forEach(s=>s.hidden=s.dataset.id!==id);el("empty").hidden=list.length!==0;el("who").value=id;document.title="LongTutor · 第 "+id+" 人"}
function refresh(id){const v=el("kind").value,t=el("search").value.trim();list=all.filter(s=>(!v||s.dataset.kind===v)&&(!t||[s.dataset.q,s.dataset.id].includes(t)));
el("who").replaceChildren(...list.map(s=>new Option("第 "+s.dataset.id+" 人 · "+s.dataset.q,s.dataset.id)));
show(list.some(s=>s.dataset.id===id)?id:(list[0]?.dataset.id||""))}
function move(d){if(list.length)show(list[(el("who").selectedIndex+list.length+d)%list.length].dataset.id)}
el("kind").onchange=()=>refresh();el("search").oninput=()=>refresh();el("who").onchange=e=>show(e.target.value);
el("prev").onclick=()=>move(-1);el("next").onclick=()=>move(1);refresh(location.hash.slice(1)||"52");
</script></html>'''
    assert doc.count('<section ')==86 and doc.count('<article ')==602
    f=out/'七稿对照.html';f.write_text(doc,encoding='utf8')
    dump(out/'lock.json',{str(x):digest(x) for x in [Path(__file__),f,root/'audit01/status.jsonl',root/'pool01/panel.jsonl']})
    print(f,f.stat().st_size)
if __name__=='__main__':run(Path(sys.argv[1]))
