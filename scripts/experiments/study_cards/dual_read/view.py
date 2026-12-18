"""Private offline comparison. No external fonts, scripts or student handles."""
from .freeze import *
import json
from .audit import grade
HTML="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>两种判断如何影响选稿</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px 18px;color:#153342;background:#f5f6f3;max-width:1180px;font:16px/1.7 "Microsoft YaHei",sans-serif}
h1{font-size:clamp(24px,3vw,34px);margin:0}h2{font-size:18px;margin:0;color:#10635b}
header,p,nav{margin:12px 0}nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
small,footer{font-size:14px;color:#536875}select,button{border:1px solid #a1b9bb;border-radius:7px;background:white;font:inherit;padding:6px 12px;max-width:100%;color:#153342;cursor:pointer}button{background:#10635b;color:white;border:none}pre{margin:6px 0;font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}
section{border:1px solid #ccdada;padding:18px;background:white;min-width:0;border-radius:12px}
main{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}aside{border-left:4px solid #19796d;padding:6px 12px;background:#e4efec}
#delta{font-weight:bold;color:#8a410d}#stats{font-weight:bold;color:#115d58}#options{width:100%}
@media(max-width:720px){main{grid-template-columns:1fr}}
</style><body><header><small>LONGTUTOR　/　固定开发集 140 人　/　六稿对照</small>
<h1>两种判断如何影响选稿</h1><p>左侧始终是原联合 42。选择一种规则，查看它实际交出的讲解。两个“同样 41 人”对照保留主规则的换稿名单，再从同引用的其余稿件中单独选最高分。还可以用右侧下拉框检查同一学生的其他备稿。评分来自旧回执，未参与选稿。</p></header>
<nav><select id="policy" aria-label="选稿规则"></select><select id="group" aria-label="筛选条件"></select><span id="stats"></span></nav>
<nav><button id="prev">上一人</button><select id="student" aria-label="学生行号"></select><button id="next">下一人</button></nav>
<aside><pre id="question"></pre><small id="history"></small></aside><p id="decision"></p>
<main><section><h2>联合 42 · 原稿</h2><p id="leftScore"></p><small id="leftRead"></small><pre id="left"></pre></section>
<section><select aria-label="比较稿件" id="options"></select><p id="rightScore"></p><small id="rightRead"></small><pre id="right"></pre></section></main>
<p id="delta"></p><footer>四维按历史、策略、连贯、理解排列。数学和教学为两个冻结模型的原始输出，量纲不同。含图题不换稿。历史信息列出学情卡上的答对与答错题号，重复表示多次作答。原文保留 LaTeX 和生成截断。<a href="../结果.md">回到结果</a></footer>
<script>
const data=__ROWS__;
const $=k=>document.getElementById(k);
const names=['联合 42','继续 SFT 42','联合 314','继续 SFT 314','修订示范','换序修订'];
const opts=(k,arr)=>$(k).replaceChildren(...arr.map(([v,t])=>new Option(t,v)));
const two=x=>x==null?'缺分':x.toFixed(2);
const policies=[['dual','两项都提高'],['ped','只看教学'],['math','只看数学'],['on_ped','同样 41 人按教学挑稿'],['on_math','同样 41 人按数学挑稿'],['cal','训练三参数'],['ungated','按名次折中'],['loose','放开引用约束']];
opts('policy',policies);
const k=()=>$('policy').value;
const picked=r=>r.use[k()];
const desc=r=>{
 const j=picked(r),a=r.avg[0],b=r.avg[j];
 return j===0?'保留':a==null||b==null?'缺分':b>a?'改善':b<a?'下降':'持平';
};
function group(){
 const groups=['换稿','改善','下降','持平','缺分','保留','全部'];
 opts('group',groups.map(g=>[g,data.filter(r=>g==='全部'||desc(r)===g||g==='换稿'&&picked(r)!==0).length]).filter(x=>x[1]>0).map(([g,n])=>[g,g+' · '+n+' 人']));
 $('stats').textContent='共换 '+data.filter(r=>picked(r)!==0).length+' 人，共有 '+data.filter(r=>r.avg[picked(r)]!=null).length+' 份评分';
 list();
}
let ids=[];
function list(){
 let g=$('group').value;
 ids=data.map((r,i)=>i).filter(i=>g==='全部'||desc(data[i])===g||g==='换稿'&&picked(data[i])!==0);
 opts('student',ids.map(i=>[i,String(i+1).padStart(3,'0')+' 号 · 题 '+data[i].q+' · '+desc(data[i])]));
 render();
}
function render(){
 const r=data[+$('student').value],j=picked(r);
 $('question').textContent=r.question;
 $('history').textContent=r.history;
 $('decision').textContent='实际选择　'+names[j]+'　/　'+desc(r)+(r.blind?'　·　含图，固定原稿':'');
 opts('options',names.map((n,i)=>[i,(i===j?'✓ ':'')+n+'　'+two(r.avg[i])]));
 $('options').value=String(j);detail();
}
function detail(){
 const r=data[+$('student').value],j=+$('options').value;
 for (const [side,i] of [['left',0],['right',j]]){
  $(side).textContent=r.texts[i];
  $(side+'Score').textContent='Content　'+two(r.avg[i])+(r.dims[i]?'　·　'+r.dims[i].join(' / '):'');
  $(side+'Read').textContent=(r.blind?'含图未读分':'数学 '+two(r.m[i])+'　教学 '+two(r.p[i]))+'　引用 '+(r.refs[i].join('、')||'无');
 }
 const a=r.avg[0],b=r.avg[j];
 $('delta').textContent=(j===picked(r)?'规则选中稿':'手动查看稿')+'与原稿的分差　'+(j===0?'0.00':a==null||b==null?'缺分，不能计算':(b>a?'+':'')+two(b-a));
}
function move(n){$('student').value=String(ids[(ids.indexOf(+$('student').value)+n+ids.length)%ids.length]);render()}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('student').onchange=render;$('options').onchange=detail;$('policy').onchange=group;$('group').onchange=list;
group();
</script></body></html>"""

def run(out):
    out.mkdir()
    paths=['freeze01','apply01','score01']
    assert all(verify(BASE/x) for x in paths)
    rows=[]
    for z,c,r,v in zip(read(BASE/'freeze01/choices.jsonl'),read(BASE/'apply01/choices.jsonl'),
                       read(BASE/'score01/paired.jsonl'),read(PACK/'public.jsonl'),strict=True):
        assert z['id']==r['id']==v['id']==c['id']
        assert list(map(digest,v['texts']))==z['h'][:6]
        h,s=v['public'][1]['content'].split('\n学情记录\n')
        history=json.loads(s.splitlines()[0])['可引用历史']
        notes=[t.splitlines()[0]+(' 答对' if t.endswith('结果: 正确') else ' 答错') for t in history]
        assert all(t.endswith(('结果: 正确','结果: 错误')) for t in history)
        vs=[r['scores'][a] for a in NAMES]
        dims=[[s[k+'_score'] for k in ('history','strategy','coherence','comprehension')] if s else None for s in vs]
        rows.append(dict(q=z['qid'],question=h.split('\n知识点:')[0],history='历史　'+('，'.join(notes) or '无'),
           avg=[grade(s) for s in vs],dims=dims,blind=z['image'],texts=v['texts'],refs=[f['refs'] for f in z['flags'][:6]],
           use=z['multi'][0]['choices']|dict(cal=c['methods']['all']['choice']),m=z.get('math',[])[:6],p=z.get('ped',[])[:6]))
    assert len(rows)==140
    f=out/'教学选稿.html'
    f.write_text(HTML.replace('__ROWS__',json.dumps(rows,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')),encoding='utf8')
    save(out/'done.json',dict(html=sha(f),rows=len(rows),code=sha(Path(__file__)),sources={x:sha(BASE/x/'done.json') for x in paths}))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
