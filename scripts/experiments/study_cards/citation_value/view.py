from .pack import *
from ..time_binding.pack import split,H
import json
PAGE="""<!doctype html><html lang=zh><meta charset=utf-8><title>旧题号从哪里来</title>
<meta name=viewport content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{background:#f5f4ef;color:#172937;font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1120px;margin:auto;padding:1rem}h1{font: bold 2.2rem serif;margin-bottom:.4rem}h2{font-size:1.22rem;margin:20px 0 6px}small,.muted{color:#475d69}nav{display:flex;flex-wrap:wrap;gap:7px;align-items:center;position:sticky;top:0;background:#f5f4efed;padding:10px 0}button,select{font:inherit;border:1px solid #14655d;border-radius:6px;padding:4px 10px;background:white;color:#123f46}button{background:#145d58;color:white;cursor:pointer}article,details{background:white;border:1px solid #dddeda;padding:12px;border-radius:9px;margin:8px 0;overflow-wrap:anywhere}details>summary{cursor:pointer}pre{font:inherit;white-space:pre-wrap;margin:.5rem 0;overflow-wrap:anywhere}.bad{color:#942d16;background:#fff2eb;border-color:#e6b19e}.good{color:#0a5a51}section{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}.tag{font-size:.85rem;font-weight:bold}h3{margin:0}strong{color:#ad411c}@media(max-width:630px){section{grid-template-columns:1fr}body{font-size:14px;padding:.6rem}}</style>
<h1>旧题号从哪里来</h1><div class=muted>开发集 · 140 人 · 92 道题 · 2026 年 12 月 16 日</div>
<nav><select id=filter><option value=all>全部</option><option value=abs>旧稿引用了历史中没有的编号</option><option value=sw>原卡引对同一题，撤卡两次跟随</option><option value=both>撤卡后，两次都跟随新编号</option><option value=real>本来就是空卡</option><option value=novel>训练样本未见六个编号</option><option value=pair>直接讲题对照的六人</option></select><button id=prev>上一个</button><select id=person></select><button id=next>下一个</button><small id=count></small></nav>
<main id=body></main>
<script>
const data=DATA,el=id=>document.getElementById(id);
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const follows=p=>['uniform','fixed'].some(a=>p[a].empty2.adjacent&&p[a].empty7.adjacent);
let selected=[];
function select(){const cond={all:p=>true,abs:p=>p.old.some(r=>r.absent.length),sw:p=>p.transition,both:follows,real:p=>p.already_empty,novel:p=>p.novel,pair:p=>p.pair};
 selected=data.filter(cond[el('filter').value]);el('person').innerHTML=selected.map((p,i)=>'<option value="'+i+'">第 '+p.number+' 人 · 题 '+p.q+'</option>').join('');show(0)}
function card(v){
 let why=v.adjacent?'命中当前编号的邻号':v.other?'命中另一编号的邻号':v.exposed?'首引在可见卡内':v.first?'其他卡外编号':'未见完整异题号';
 return '<article class="'+(v.adjacent||v.other?'bad':'')+'"><div class=tag>当前 ['+v.current+']　'+why+'</div><pre>'+esc(v.text)+'</pre></article>'}
function draft(r){
 let score=r.score, s=score?[score.history_score,score.strategy_score,score.coherence_score,score.comprehension_score]:null;
 let why=r.absent.length?'全部 199 条均无 '+esc(r.absent.join('、')):r.visible?'引用均在可见卡内':r.role=='number'?'含未展示记录':({direct:'直接讲题',implicit:'有过往措辞',general:'泛化回忆或掌握'})[r.role];
 return '<details class="'+(r.absent.length?'bad':'')+'"><summary>'+esc(r.sources.join(' / '))+'　'+why+'　'+(s?'四维均分 '+(s.reduce((a,b)=>a+b)/4).toFixed(2)+'　('+s.join(' / ')+')':'未评分')+'</summary><pre>'+esc(r.text)+'</pre></details>'}
function show(i){
 if(!selected.length){el('count').textContent='0 人';el('body').innerHTML='当前筛选没有记录';return}
 i=(+i+selected.length)%selected.length;el('person').value=String(i);el('count').textContent=(i+1)+' / '+selected.length;
 let p=selected[i];let html='<h2>第 '+p.number+' 人 · 原题 ['+p.q+']'+(p.already_empty?' · 真实空卡':'')+'</h2><article><pre>'+esc(p.cur)+'</pre><small>'+esc(p.diag)+'</small></article>';
 html+='<details><summary>可见作答记录 · '+p.hist.length+' 条</summary>'+p.hist.map(h=>'<pre>'+esc(h)+'</pre>').join('<hr>')+'</details>';
 html+='<h2>同一道题换两个编号</h2><div class=muted>每个新编号与它的前后两号均未出现在此人的 199 条历史中。只看前 16 词元，无指定开头，未评分。'+(p.novel?'这六个编号也未出现在固定 420 条训练样本的题首、可见旧题号和参考引证中。':'')+'</div>';
 for(let a of ['uniform','fixed']){html+='<h2>'+(a=='uniform'?'联合 42':'固定位置训练后')+'</h2>';for(let t of ['visible','empty'])html+=(t=='visible'?'保留原卡':'使用空卡')+'<section>'+card(p[a][t+'2'])+card(p[a][t+'7'])+'</section>'}
 html+='<h2>原题号下的旧稿 · '+p.old.length+' 份</h2><div class=muted>展开查看完整回答。括号内依次是历史、策略、连贯和易懂。旧分只对应下方原文。相同来源的不同输入未合并。</div>'+p.old.map(draft).join('');el('body').innerHTML=html}
el('filter').onchange=select;el('person').onchange=()=>show(el('person').value);
el('prev').onclick=()=>show(+el('person').value-1);el('next').onclick=()=>show(+el('person').value+1);select();
</script></html>"""

def run(out,stage,audit,switch):
    out.mkdir()
    p=BASE/stage
    assert load(BASE/audit/'done.json')['source']==sha(p/'done.json')
    for f in [p,BASE/'score01',BASE/'ground01']:verify(f)
    novel=load(BASE/audit/'done.json')['novel']
    paired=[x['number'] for x in load(BASE/'score01/results.json')['0_direct_number']['obs']]
    dev=read(TB/'full_panel01/dev.jsonl')
    study=read(BASE/'ground01/replies.jsonl')
    panel=read(p/'paired.jsonl')
    assert verify(BASE/switch)['source']==sha(p/'done.json')
    switches={v['number'] for v in read(BASE/switch/'switch.jsonl') if v['fixed']['strict']}
    for x,w in zip(panel,dev,strict=True):
        assert x.pop('id')==w['id']
        cur,c,t=split(w)
        past=[{k:z[k] for k in ['sources','score','absent','text','role','visible']} for z in study if z['id']==w['id']]
        x.update(transition=x["number"] in switches,cur=cur,diag=t,hist=c[H],novel=x['number'] in novel,pair=x['number'] in paired,old=sorted(past,key=lambda r:not r['absent']))
    assert len(panel)==140 and sum(len(x['old']) for x in panel)==1947
    dst=out/'旧题号从哪里来.html'
    dst.write_text(PAGE.replace('=DATA,','= '+json.dumps(panel,ensure_ascii=False).replace('<','\\u003c')+','),'utf8')
    save(out/'done.json',dict(code=sha(Path(__file__)),api=0,source=sha(p/'done.json'),hashes={dst.name:sha(dst)}))
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
