"""Standalone, local case browser. No network or third party assets."""
from pathlib import Path
import json,sys
from .fit import rows,write,dump,digest,SEEDS,PACK
from .score import sig
PAGE=r"""<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>LongTutor · 换稿复核</title>
<style>*{box-sizing:border-box}body{max-width:1120px;margin:32px auto;padding:0 16px;color:#18344a;background:#f1f5f5;font:16px/1.75 'Microsoft YaHei',sans-serif}
h1{font-size:27px;margin:4px 0}small,summary{color:#08675d;font-weight:bold}summary{cursor:pointer}button,select{font:inherit;color:inherit;border:1px solid #afc4c5;border-radius:6px;background:white;padding:6px 12px;max-width:100%;margin:3px}
button{cursor:pointer}button:hover,select:hover{background:#d8eae7}article,section,details{margin:12px 0;padding:18px 22px;background:white;border-radius:12px}article{border-top:4px solid #7199ad}article+article{border-color:#087360}b{color:#07596a}p{margin:6px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;margin:8px 0}em{font-style:normal;display:block;color:#994615}#summary{font-size:15px;color:#4a666a} @media(max-width:760px){.pair{grid-template-columns:1fr;gap:0}article{margin:5px 0}}</style>
<small>LONGTUTOR　/　开发集 · 2026.12.16</small>
<h1>换了这份讲解，学生看到的哪一步变了？</h1>
<p>先看第 105 人。原稿用 62 减去括号里的数，换稿把顺序颠倒了。第 25 人则相反，换稿避开了错误的常数计算。</p>
<div><button id="loss">看减法换错</button><button id="win">看除法改对</button><button id="six">看六稿四维评分</button></div>
<section><label>学生 <select id="person"></select></label><label> 规则 <select id="rule"></select></label><label> 种子 <select id="seed"></select></label>
<p id="summary"></p><b id="q"></b><pre id="stem"></pre></section>
<div class="pair"><article><b id="lt"></b><em id="le"></em><pre id="l"></pre></article><article><b id="rt"></b><em id="re"></em><pre id="r"></pre></article></div>
<details open><summary>两份讲解提及的历史作答</summary><pre id="hist"></pre></details>
<details><summary>该学生当时的完整公开输入</summary><pre id="pub"></pre></details>
<p>七稿按数学有效和引用合格分别复核。引用合格只说明题号在可见记录中、做对且无冲突，不保证类比贴切。六稿属于另一批回答，评分来自北邮 DeepSeek V4 Flash。两批共用学生，请勿把分数移到另一份正文。</p>
<script>
const data=REPLACE, el=id=>document.getElementById(id),show=(id,s)=>el(id).textContent=s
let pool='seven'
function options(id,values){el(id).replaceChildren(...values.map(([k,s])=>new Option(s,k)))}
options("seed",[1216,42,314,2718,2026].map(x=>[x,x]))
function load(p,i,rule){
 pool=p
 options("person",data[p].map(t=>[t.i,'第 '+t.i+' 人 · 题 '+t.q]))
 el('person').value=i
 options("rule",[['forced_rule','原引用规则 · 全量保守'],['full_sd','允许保留原稿 · 全量保守'],['adaptive','逐轮选样 · 第三轮'],['frozen','冻结排序 · 第三轮'],['last','取末行分最高'],['short','取最短稿'],...data[p][0].d.map((a,k)=>['d'+k,'直接看稿 '+(k+1)+' · '+a.arm])])
 el('rule').value=rule;draw()
}
function draw(){
 const r=el('rule').value,t=data[pool].find(t=>t.i==el('person').value),seed=el('seed').value
 const train=['adaptive','frozen'].includes(r)
 el('seed').disabled=!train
 const k=r.startsWith('d')?Number(r.slice(1)):t.pick[train?r+'_'+seed+'_3':r]
 const seven=pool=='seven'
 show('summary',seven?'七稿 · 无图 86 人　｜　数学复核与历史核对，未使用 Content 分数。':'六稿 · 全部 140 人　｜　依次为历史、策略、连贯、理解。含图题按规则保留原稿。')
 show('q','第 '+t.i+' 人 · '+(k?'换为第 '+(k+1)+' 稿':'保留原稿')+(t.forced?'　原规则强制换稿':''))
 show('pub',t.pub);show('stem',t.pub.split('\n知识点:')[0].replaceAll('$$',''))
 function side(a,id,title){
 show(id+'t',title+' · '+a.arm+'　引用'+(a.ok?'合格':'未通过'))
 show(id+'e',a.note);show(id,a.text)
 }
 side(t.d[0],'l','原稿');side(t.d[k],'r','对照')
 const ids=new Set([...t.d[0].ids,...t.d[k].ids])
 const notes=JSON.parse(t.pub.split('\n学情记录\n')[1].split('\n')[0])['可引用历史']
 show('hist',Array.from(ids).map(h=>notes.filter(s=>s.startsWith('['+h+']\n')).join('\n\n')||'['+h+'] 不在可引用列表中').join('\n\n')||'未发现旧题编号')
}
for(const id of ['rule','person','seed'])el(id).onchange=draw
el('loss').onclick=()=>load('seven',105,'forced_rule')
el('win').onclick=()=>load('seven',25,'full_sd')
el('six').onclick=()=>load('six',data.six.find(t=>t.pick.full_sd).i,'full_sd')
el('loss').onclick()
</script></html>"""
def run(out):
    out.mkdir();root=out.parent
    panel=rows(PACK/'public.jsonl')
    payload={}
    for pool in ['seven','six']:
        d=rows(root/f'fit02/{pool}.jsonl')
        r=rows(root/f'retain02/{pool}.jsonl')
        m=rows(root/f'match01/{pool}.jsonl')
        s=rows(root/('audit02/cases.jsonl' if pool=='seven' else 'score02/six.jsonl'))
        items=[]
        for t,z,a,h in zip(d,s,r,m,strict=True):
            assert t['i']==z['i']==a['i']==h['i']
            choices={k:v for k,v in t['choice'].items() if k in ['last','short'] or (k.startswith(('adaptive_','frozen_')) and k.endswith('_3'))}
            for k in ('full_sd','forced_rule'):choices[k]=a['choice'][k][0]
            drafts=[]
            for i,arm in enumerate(t['arms']):
                if pool=='seven':
                    pub=z['public'];u=z['drafts'][i]
                    text=u['text'];tag=u['label']
                    note={'P':'数学有效','E':'数学有误','U':'未判明'}[tag[0]]+('，直接报答案' if 'D' in tag else '')+'。'+u['why']
                else:
                    row=panel[t['i']-1];pub=row['public'][1]['content'];text=row['texts'][i]
                    score=z['score'][arm]
                    if score:
                        scores=[score[k+'_score'] for k in ['history','strategy','coherence','comprehension']]
                        note=' / '.join(map(str,scores))+'　均分 %.2f'%(sum(scores)/4)
                    else:note='缺分，保留分母'
                assert sig(text)==t['hash'][i]
                drafts.append(dict(arm=arm,text=text,note=note,**t['flags'][i]))
            items.append(dict(i=t['i'],q=t['q'],pub=pub,pick=choices,d=drafts,forced=h['forced']))
        payload[pool]=items
    path=out/'换稿复核.html'
    path.write_text(PAGE.replace('REPLACE',json.dumps(payload,ensure_ascii=False).replace('<',r'\u003c')),'utf8')
    dump(out/'done.json',dict(entry=digest(Path(__file__)),sha=digest(path),counts=[len(k) for k in payload.values()]))
if __name__=='__main__':run(Path(sys.argv[1]))
