"""Standalone local evidence browser. No remote assets, write-back, gold text, or external endpoints."""
from .common import *
from .content_tables import GROUP,NAMES,METRIC
HTML=r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>LongTutor　同题教学对照</title>
<style>
:root{font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif;color:#162f36;background:#f3f5f2;--t:#126354;--line:#d1dcd8;--w:#903a24;--muted:#4a6468}
*{box-sizing:border-box}body{margin:0}main{max-width:1270px;margin:0 auto;padding:28px 32px 54px}header{background:#10343c;color:#fff}
header main{padding:32px}h1,h2,h3,p{margin:0 0 8px}h1{font-size:clamp(24px,3.1vw,40px);line-height:1.35;letter-spacing:.015em}h2{font-size:21px}h3{font-size:17px}
.kicker{display:flex;gap:24px;flex-wrap:wrap;font:600 13px/1.7 system-ui;letter-spacing:.1em;color:#ace6ce;margin-bottom:9px}
header p{color:#d8ece9;font-size:15px;margin:12px 0 0}section{margin:0 0 24px}section.box,.card{background:white;border:1px solid var(--line);padding:20px 22px;border-radius:12px}
.line{display:flex;align-items:center;gap:12px;justify-content:space-between;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
small,.m{color:var(--muted);font-size:14px}.n,table{font-variant-numeric:tabular-nums}small{display:block}
select,input,button{font:inherit;color:inherit;border:1px solid #adbfbd;border-radius:7px;background:#fff;max-width:100%;min-height:41px;padding:5px 10px}button{cursor:pointer}
button:hover,button.pick{background:#d8efe8;border-color:var(--t);color:#084f41}button:disabled{cursor:auto;opacity:.55}button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #bf7920}
label{display:flex;gap:7px;align-items:center;font-size:15px;flex-wrap:wrap}#search{width:180px}.tablewrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap}th,td{padding:9px 12px 9px 0;border-bottom:1px solid #e2eae7;text-align:right}th{font-size:14px;color:var(--muted);font-weight:500}th:first-child,td:first-child{text-align:left}
td.plot,th.plot{width:34%;text-align:center;padding-right:22px}
.axis{display:flex;justify-content:space-between;gap:25px;font-size:12px}.track{height:24px;width:100%;position:relative;background:linear-gradient(90deg,#faf1ed 50%,#e6f4ef 50%);border-radius:4px}
.track:before{content:"";position:absolute;border-left:1px solid #687b7d;height:100%;left:50%}
.whisk{height:6px;position:absolute;top:9px;background:#8c9fa0;border-radius:3px}
.point{height:14px;min-width:4px;position:absolute;top:5px;background:#0a5e53;border-radius:3px;transform:translateX(-2px)}.loss{background:#a6422c}
.bar{display:flex;gap:10px 18px;align-items:center;flex-wrap:wrap;margin:10px 0}
.w{color:var(--w)}.tag{font-size:13px;font-weight:600;letter-spacing:.02em;color:#185b50;border-radius:5px;background:#e2f2ec;padding:3px 6px;display:inline-block;margin:0 5px 5px 0}
.tag.bad{background:#fae9e3;color:var(--w)}.tag.alt{background:#e9eeee;color:#385a5f}.case{border-top:1px solid var(--line);padding-top:15px;margin-top:18px}
#others{display:flex;gap:7px;flex-wrap:wrap;align-items:center;font-size:14px}#others button{min-height:32px}article{overflow-wrap:anywhere}
.stem{font-size:19px;font-weight:600;margin:9px 0 11px}.choice{border-top:1px solid var(--line);padding-top:10px;display:flex;gap:9px 24px;flex-wrap:wrap}
.card{padding:18px}.score{font-size:26px;font-weight:bold}.self{border:2px solid var(--t);padding:17px}.card .line{gap:8px}.card h3{margin-bottom:0}.quote{white-space:pre-wrap;line-height:1.78;margin:14px 0 18px}
details{padding-top:8px;margin-top:8px;border-top:1px solid #e3eae6}summary{cursor:pointer;color:var(--t);font-size:14px;font-weight:600}details p{white-space:pre-wrap;margin-top:8px;font-size:14px}.card .m{margin:8px 0 0}.sub{border-left:3px solid #bcd4cd;padding-left:13px;margin:10px 0;font-size:15px}
#previous,#next{min-width:55px}.smallbtn{display:flex;gap:6px}footer{font-size:14px;color:var(--muted);padding:4px 0}#noresult{padding-block:20px}
@media(max-width:950px){.grid{grid-template-columns:1fr}.tablewrap{margin-right:-8px}main,header main{padding:20px}section.box{padding:16px}.plot{min-width:175px}}
@media(max-width:560px){main,header main{padding:14px}section.box{padding:13px}.card{padding:14px}h2{font-size:18px}.bar{gap:8px}.choice{display:grid;gap:4px}#search{width:132px}label{font-size:14px}.kicker{gap:5px 10px}#person{width:100%}#meter{width:100%}}
@media print{header{background:#fff;color:#10343c}header p,.kicker{color:#224f4a}#controls,button{display:none}.grid{display:block}.card{break-inside:avoid;margin-top:12px}}
#situation,details,.stem,.sub{min-width:0;overflow-wrap:anywhere}
@media(max-width:690px){
h1{font-size:22px;text-wrap:balance}
.tablewrap:has(#delta){margin:0;overflow:visible}
table:has(#delta),#delta{width:100%;display:block}
table:has(#delta) thead{display:none}
#delta tr{display:grid;grid-template-columns:1fr auto;align-items:center;gap:3px 6px;padding:10px 0;border-top:1px solid var(--line)}
#delta td{padding:0;border:0;font-size:14px}
#delta td:first-child{font-weight:600}
#delta td:nth-child(3){grid-row:1;grid-column:2;text-align:right;font-weight:600}
#delta td:nth-child(2){grid-column:1;text-align:left;color:var(--muted);font-size:13px}
#delta td:nth-child(2):before{content:"不同稿 "}
#delta td.plot{grid-column:1/-1;width:100%;margin:4px 0}
#delta td:nth-child(5),#delta td:nth-child(6){grid-column:1/-1;text-align:left;color:var(--muted);font-size:13px}
#delta td:nth-child(5):before{content:"98.33% 区间　"}
#delta td:nth-child(6):before{content:"胜 / 平 / 负 / 未定　"}
}
</style>
<header><main><div class="kicker"><span>LONGTUTOR</span><span>教学决策与正文</span><span>2026.12.18</span></div>
<h1>同一个学生，先问还是先给提示？</h1><p>140 名开发学生 · 92 道错题 · 固定预测诊断 · 420 份实稿 · 415 份有效评分</p></main></header>
<main>
<section class="box"><div class="line"><h2>本人状态选稿与五个参照的分差</h2><label>范围<select id="group"></select></label></div>
<p class="m" id="meter"></p>
<div class="tablewrap"><table aria-label="配对分差"><thead><tr><th>本人减参照</th><th>不同稿</th><th>全分母分差</th><th class="plot"><div class="axis"><span id="min"></span><span>0</span><span id="max"></span></div></th><th>98.33% 区间</th><th>胜 / 平 / 负 / 未定</th></tr></thead><tbody id="delta"></tbody></table></div>
<p class="m" style="margin-top:12px">向右表示本人方案更高。深色为分差或缺分允许范围，灰线按题簇配对重抽。主比较为原部署、总体、错配。两种固定动作及分组为补充。每份缺分只在 1 至 5 之间取界，两边用同一稿时分差为 0。</p>
<details><summary>查看各组有效评分和全分母范围</summary><div class="tablewrap"><table><thead><tr><th>选稿方式</th><th>有效数</th><th>历史</th><th>策略</th><th>连贯</th><th>理解</th><th>总体</th><th>总体全分母</th></tr></thead><tbody id="arms"></tbody></table></div></details>
</section>
<section class="box"><h2>逐人核对实际发言</h2>
<div id="controls"><div class="bar"><label>定位<input id="search" placeholder="学生序号或题号" autocomplete="off"></label><label>筛选<select id="filter"><option value="all">当前范围内所有人</option><option value="total">本人和总体换稿</option><option value="other">本人和错配换稿</option><option value="mistake">本人稿有数学错误</option><option value="history">至少一稿错述旧题</option><option value="missing">至少一稿缺分</option></select></label>
<button id="reset">清空筛选</button></div><div class="bar"><select id="person" aria-label="学生序号"></select><div class="smallbtn"><button id="previous">上一人</button><button id="next">下一人</button></div><span id="count" class="m" aria-live="polite"></span></div></div>
<p id="noresult" hidden>没有符合条件的记录。可以清空筛选。</p>
<div id="situation"></div></section>
<section class="grid" id="copies"></section>
<footer>本机只读。题面中的图只显示原有占位；判读 A 为把关键关系留给学生，H 为已给出关系或操作，N 为不明。正文数学由同一名审阅者逐稿核查，裁判只比较参考正文与模型稿。总体分为独立评分，不能替代真实学习效果。切换学生时保留当前筛选，筛选不会重算上方预定统计。</footer>
</main>
<script id="evidence" type="application/json">__DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id),D=JSON.parse(el('evidence').textContent),A=['original','ask','hint'],R=['total','own','other'],
T={original:'原部署',ask:'先问',hint:'先提示',total:'总体',own:'本人',other:'错配'},
esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'","&#39;"),
f=x=>x==null?'缺分':x.toFixed(3),d=x=>(x>0.0005?'+':'')+f(Math.abs(x)<.0005?0:x),
bd=(x,y,fn=d)=>Math.abs(x-y)<1e-8?fn(x):'['+fn(x)+', '+fn(y)+']',
tag=(x,style='')=>'<span class="tag '+style+'">'+esc(x)+'</span>',td=x=>'<td>'+x+'</td>';
let filtered=[],selected=569;
el('group').innerHTML=Object.entries(D.g).map(([key,x])=>'<option value="'+key+'">'+x.title+'</option>').join('');
function plot(){
 let z=D.g[el('group').value],people=z.n,ref=['original','total','other','ask','hint'];
 let width=Math.ceil(10*Math.max(.25,...ref.map(a=>Math.max(...z.delta[a].ci.map(Math.abs)))))/10;
 let left=x=>(x/width+1)*50,wide=(x,y)=>(y-x)/width*50;
 el('min').textContent='−'+width.toFixed(1);el('max').textContent='+'+width.toFixed(1);
 el('meter').textContent=people+' 人，'+z.clusters+' 个题簇。每人比较本人规则选出的同一份稿，单位为 Content 总体分。';
 el('delta').innerHTML=ref.map(k=>{
  let o=z.delta[k],ci=o.ci;
  return '<tr>'+td(D.labels[k])+td(o.distinct)+td(bd(o.lower,o.upper))+'<td class="plot"><div class="track"><div class="whisk" style="left:'+left(ci[0])+'%;width:'+wide(...ci)+'%"></div><div class="point '+(o.upper<0?'loss':'')+'" style="left:'+left(o.lower)+'%;width:'+wide(o.lower,o.upper)+'%"></div></div></td>'+td(bd(...ci))+td([o.positive,o.tied,o.negative,o.missing].join(' / '))+'</tr>';
 }).join('');
 el('arms').innerHTML=Object.entries(z.arms).map(([k,v])=>'<tr>'+td(D.labels[k])+td(v.n+'/'+people)+v.s.map(s=>td(f(s))).join('')+td(bd(...v.range,f))+'</tr>').join('');
}
function match(x){
 let v=el('filter').value,term=el('search').value.trim().replace('#','');
 let ok=!term||String(x.u).includes(term)||x.q.includes(term);
 if(!ok)return false;
 if(v==='all')return true;
 if(v==='missing')return A.some(a=>!x.values[a]);
 if(v==='mistake')return x[x.choice.own].label.math==='E';
 if(v==='history')return A.some(a=>x[a].annotations.some(t=>t.code==='D'));
 return x.choice.own!==x.choice[v];
}
function list(){
 let z=D.g[el('group').value];filtered=D.x.filter(t=>z.users.includes(t.u)&&match(t));
 el('person').innerHTML=filtered.map(t=>'<option value="'+t.u+'">学生 '+t.u+'　题 '+t.q+'　'+T[t.choice.own]+'</option>').join('');
 if(!filtered.some(x=>x.u===selected))selected=filtered[0]?.u;
 render();
}
function draft(t,k){
 let x=t[k],l=x.label,score=t.values[k],s=score?score.overall_score:'缺分',self=k===t.choice.own;
 let marks=tag(l.action+' · '+({A:'留给学生',H:'给出关系或操作',N:'无法判断'})[l.action],'alt')+tag(({M:'有可核实步骤',E:'明确数学错误',U:'数学未确定',Z:'没有可核新判断'})[l.math],l.math==='E'?'bad':'alt');
 if(!x.ended)marks+=tag('未见结束符','bad'); if(l.leak)marks+=tag('报所求答案','bad');if(l.repeat)marks+=tag('重复','bad');if(l.trace)marks+=tag('推测过程或能力','bad');
 for(let v of x.claims){ if(v.scope==='absent') marks+=tag('本人历史无题 '+v.q,'bad');if(v.record==='conflict') marks+=tag('正误冲突 '+v.q,'bad');if(v.scope==='personal_only') marks+=tag('题 '+v.q+' 不在卡内','bad');}
 let notes=x.annotations.filter(v=>v.note||v.hours>=24).map(v=>'<p class="w">题 '+esc(v.q)+'　'+esc(v.note||'')+(v.hours>=24?' “刚才”距当前 '+f(v.hours/24)+' 天。':'')+'</p>').join('');
 let vals=score?D.fields.map(([code,title])=>title+' '+score[code]).join('　'):'未得到有效裁判分。此稿保留在全分母中。';
 return '<article class="card '+(self?'self':'')+'"><div class="line"><h3>'+T[k]+'</h3><span class="score">'+s+'</span></div><div>'+R.filter(a=>t.choice[a]===k).map(a=>tag(T[a]+'选用')).join('')+'</div><small>'+x.tokens+' 个词元 · 请求位 '+t.slots[k]+'</small><p class="quote">'+esc(x.text)+'</p><div>'+marks+'</div><p class="m">'+esc(l.basis)+'</p>'+notes+'<details><summary>裁判分项与原理由</summary><p>'+vals+'</p><p>'+esc(x.reason||'')+'</p></details></article>';
}
function render(){
 let i=filtered.findIndex(x=>x.u===selected),t=filtered[i];
 el('previous').disabled=i<=0;el('next').disabled=i<0||i>=filtered.length-1;
 el('noresult').hidden=Boolean(t);el('count').textContent=(i+1)+' / '+filtered.length;
 if(!t){el('copies').innerHTML='';el('situation').innerHTML='';return;}
 el('person').value=String(t.u);
 let classmates=filtered.filter(y=>t.q===y.q);
 let choices=R.map(a=>'<span>'+T[a]+' '+f(t.score[a])+' → <b>'+T[t.choice[a]]+'</b></span>').join('');
 el('situation').innerHTML='<div class="case"><div>'+tag('题 '+t.q)+tag(t.strict?'严格时序':'有同刻记录','alt')+(t.image?tag('含图，只有文字占位','bad'):'')+tag(t.prediction,'alt')+'</div><p class="stem">'+esc(t.stem)+'</p><small>预测对应的策略为 '+esc(t.strategy)+'，局部参考来自 '+t.batches+' 个作答时刻，权重 '+t.support+'。阈值 0.75，达到则先问。</small><div class="choice n">'+choices+'</div><details><summary>查看三稿共用的 '+t.history.length+' 条可见记录</summary>'+t.history.map(a=>'<div class="sub">'+tag('题 '+a.q,'alt')+tag(a.y?'答对':'答错',a.y?'':'bad')+' '+esc(a.t.replace('T',' '))+'<br>'+esc(a.body)+'</div>').join('')+'</details></div><div class="bar" id="others">筛选内同题 '+classmates.length+' 人 '+classmates.map(y=>'<button data-u="'+y.u+'" class="'+(y.u===t.u?'pick':'')+'">'+y.u+' · '+T[y.choice.own]+'</button>').join('')+'</div>';
 el('copies').innerHTML=A.map(a=>draft(t,a)).join('');
 el('others').querySelectorAll('button').forEach(b=>b.onclick=()=>{selected=Number(b.dataset.u);render()});
}
el('person').onchange=()=>{selected=Number(el('person').value);render()};
el('group').onchange=()=>{plot();list()};el('search').oninput=list;el('filter').onchange=list;
el('reset').onclick=()=>{el('search').value='';el('filter').value='all';el('group').value='all';selected=569;plot();list()};
for(let [id,k] of [['previous',-1],['next',1]])el(id).onclick=()=>{let t=filtered[filtered.findIndex(t=>t.u===selected)+k];if(t){selected=t.u;render()}};
plot();list();
</script></html>"""
def run(out,paired,interpret,score):
    data=rows(pin(interpret,'samples.jsonl'))
    cfg=load(pin(score))
    assert cfg['valid']==415 and sha(SLOTS/'scores.jsonl')==cfg['files']['scores.jsonl']
    reasons={t['slot']:t for t in rows(SLOTS/'scores.jsonl')}
    for x in data:
        for k in ARMS:
            t=reasons.get(x['slots'][k]);assert (t or {}).get('content_scores')==x['values'][k]
            x[k]['reason']=(t or {}).get('reason')
    by=groups(data);by.update(AH=[t for t in data if t['pair']=='AH'],other_action=[t for t in data if t['pair']!='AH'],
       image=[t for t in data if t['image']],text=[t for t in data if not t['image']],support=[t for t in data if t['support']>0],
       no_support=[t for t in data if not t['support']])
    group={}
    for k,title in GROUP.items():
        z=load(pin(paired,k+'.json'))
        assert z['n']==len(by[k])
        a={s:dict(n=g['valid'],s=[g['stats'][field]['observed'] for field in FIELDS[:5]],
                 range=[g['stats']['overall_score'][v] for v in ('lower','upper')]) for s,g in z['arms'].items()}
        delta={s[4:]:dict(**g['stats']['overall_score'],distinct=g['distinct_slot']) for s,g in z['deltas'].items() if s.startswith('own-')}
        group[k]=dict(users=[v['u'] for v in by[k]],title=title,n=z['n'],clusters=z['clusters'],arms=a,delta=delta)
    bundle=dict(x=data,g=group,fields=list(METRIC.items())[:4],labels=NAMES)
    s=json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e')
    assert '</script' not in s and json.loads(s)['x']==data
    path=out/'同题三稿.html';text(path,HTML.replace('__DATA__',s))
    dump(out/'samples.jsonl',[dict(u=x['u'],q=x['q'],slots=x['slots']) for x in data])
    write(out/'verified.json',dict(n=len(data),file=sha(path),sources=[paired,interpret,score],api=0))
    print(len(data),'cases',len(group),'subgroups',len(reasons),'ratings')
