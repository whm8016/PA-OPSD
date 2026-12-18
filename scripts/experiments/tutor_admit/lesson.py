"""Build offline readers from saved generation and score artifacts. Never regenerate text."""
from .plan import *
import json
from html import escape
def paragraph(x):
    return '<pre>'+escape(x)+'</pre>'
def card(title,text,caption,score=''):
    return '<article><h3>'+escape(title)+'<small>'+escape(score)+'</small></h3>'+paragraph(text)+'<div class="muted">'+escape(caption)+'</div></article>'
def page(o,name,title,caption,panels,filters):
    head=(HERE/'view.html').read_text('utf8').split('<main>')[0]
    head=head.replace('LongTutor · 逐人读原稿',title)
    chunks=[head,'<style>section{margin-bottom:20px}.muted{margin-top:auto;border-top:1px solid #e0e6dd;padding-top:12px} h3{font-size:18px;color:#155e63}h3 small{font-weight:400} pre{line-height:1.7} .sheet{margin-bottom:20px} nav{position:sticky;top:0;background:#f5f5ef;z-index:1}.sel{font-size:14px} [hidden]{display:none!important}</style><main><header><div class="cap">LONGTUTOR　 /　 7B</div><h1>'+title+'</h1><small>'+caption+'</small></header>',
        '<nav><button id="prev">←</button><select id="pick" aria-label="学生"></select><button id="next">→</button><select id="filter" class="sel" aria-label="筛选"><option value="all">全部</option>']
    for k,x in filters.items():
        if any(k in panel['filter'] for panel in panels):chunks.append('<option value="'+k+'">'+x+'</option>')
    chunks.append('</select><small id="count"></small></nav>')
    for n,x in enumerate(panels):
        chunks.append('<div class="case" data-f="all '+ ' '.join(x['filter'])+'" data-title="'+escape(x['title'])+'" '+('hidden' if n else '')+'>'+x['html']+'</div>')
    chunks.append("""<script>
const $=name=>document.getElementById(name),all=[...document.querySelectorAll('.case')];
let subset=[],i=0;
function draw(){
 all.forEach(p=>p.hidden=true);subset[i].hidden=false;$('pick').selectedIndex=i;
 $('prev').disabled=i===0;$('next').disabled=i===subset.length-1;
 $('count').textContent=(i+1)+' / '+subset.length;window.scrollTo(0,0)}
function list(){
 subset=all.filter(p=>p.dataset.f.split(' ').includes($('filter').value));i=0;
 $('pick').replaceChildren(...subset.map(p=>new Option(p.dataset.title)));draw()}
$('prev').onclick=()=>{i--;draw()};$('next').onclick=()=>{i++;draw()};
$('pick').onchange=()=>{i=$('pick').selectedIndex;draw()};$('filter').onchange=list; list();
</script></main></html>""")
    path=o/name;path.write_text(''.join(chunks),'utf8')
    add(o/'manifest.jsonl',dict(file=path.name,sha=digest(path),count=len(panels)))
def context(u):
    return '<div class="sheet"><div class="cap">当前题</div>'+paragraph(u[0])+'<details><summary>查看这名学生可见的旧记录（'+str(len(u)-1)+'）</summary>'+''.join(paragraph(y) for y in u[1:])+'</details></div>'
def examples(o):
    b=o.parent;o.mkdir();panels=[]
    label={'history':'历史 80% · 提示 20%','hint':'历史 20% · 提示 80%','all':'逐词元等权'}
    kinds={'F':'直接讲题','B':'给旧题号与对错','E':'给完整旧题事实'}
    for x in rows(b/'lineage01/examples.jsonl'):
        title=f"训练 {x['i']}　·　题 {x['q']}"
        content=context(x['source'])+'<details><summary>训练时共用的示范</summary>'+paragraph(''.join(x['target']))+'</details>'
        filt=[]
        if len(set(r['mode'] for r in x['rounds']))>1:filt.append('diff')
        for j,r in enumerate(x['rounds']):
            content+='<h2>'+['父代','更新 12 步','更新 24 步'][j]+'　→　下一轮'+label[r['mode']]+'</h2><section>'
            for v in r['feedback']:
                key=v['name'][-1]
                if v['unclear']:filt.append('fail')
                content+=card(kinds[key],v['text'],v['reason'],'研究核查 '+v['code'])
            content+='</section>'
        panels.append(dict(title=title,filter=filt,html=content))
    assert len(panels)==24
    page(o,'训练过程.html','为什么这轮多学历史，下一轮多学数学？','三次读出都发生在下一轮更新之前。后两份包含已给定的开头，不能当作普通输入的成绩。研究核查的解释可能出错，核对时以题面为准。',panels,{'diff':'训练重点变化','fail':'反馈有缺失'})
def develop(o,summary,evidence):
    b=o.parent;o.mkdir()
    table={(t['i'],t['name']):t for t in rows(b/summary/'items.jsonl')}
    checks={(t['i'],t['name']):t for t in rows(b/evidence/'items.jsonl')}
    people=rows(b/'bank02/dev.jsonl')
    labels={'live':'逐轮调整','fixed':'冻结分配','once':'普通 SFT','perm':'错位分配','parent':'训练前'}
    orig={k:rows(PRE/'fit01/result/live3_dev.jsonl' if k=='parent' else b/'cycle03/result'/(k+'_dev.jsonl')) for k in labels}
    dims=['history_score','strategy_score','coherence_score','comprehension_score']
    panels=[]
    for j,t in enumerate(people):
        i=t['i'];title=f"开发 {i}　·　题 {facts(t)[0]}"
        c=context(elements(t))+'<section>';filt=[]
        for k,name in labels.items():
            x=orig[k][j];v=table[i,k];s=v['score'];assert x['id']==v['id']==t['id'] and t['prompt']==x['prompt']
            mark='未评分' if not s else '均分 %.2f'%s['avg']
            desc='' if not s else '历史 / 策略 / 连贯 / 易懂　'+' / '.join(str(s[d]) for d in dims)
            if (i,k) in checks:
                y=checks[i,k];assert x['content']==y['text']
                desc+='　｜　研究核查 '+y['code']+'　'+y['reason']
                if k=='live':
                    filt.append('text')
                    if y['math']:filt.append('math')
                    if y['use']:filt.append('use')
            c+=card(name,x['content'] or '（空稿）',desc,mark)
        c+='</section>'
        u=table[i,'live']['score']
        if u and all(table[i,k]['score'] for k in ('once','fixed')):
            diffs=[u['avg']-table[i,k]['score']['avg'] for k in ('once','fixed')]
            if min(diffs)>0:filt.append('win')
            if max(diffs)<0:filt.append('loss')
        panels.append(dict(title=title,filter=filt,html=c))
    assert len(panels)==140
    page(o,'开发集原稿.html','没有给定开头时，导师自己怎么讲？','固定开发 140 人，均为原始部署回复。均分来自官方 Content 单项的四个维度。研究核查只覆盖 61 人，与四维评分彼此独立。',panels,{'win':'同时高于普通与冻结','loss':'同时低于普通与冻结','text':'有额外研究核查','math':'动态组当前数学错','use':'动态组有具体联系且合格'})
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
