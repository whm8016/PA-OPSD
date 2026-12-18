"""Matched supplemental readout. Never replace the official LongTutor score."""
from .feedback import campus
from .verify import audit
from ..tutor_repair.task import Path,read,rows,add,write,digest,facts
from ..tutor_admit.assess import labels,judge
from ..tutor_admit.explicit import status as explicit
from ..tutor_admit.lesson import context,card,page
from ..tutor_admit.progress import ledger
from ..tutor_admit.dk import main
from .source import elements
import ctypes,sys

NAMES={'parent':'父代','uniform':'均匀','fixed':'冻结首轮权重','shuffle':'类内置换','rank':'逐轮重算权重','live':'重算并引入新错稿'}

def report(o,stage,dk):
    b=o.parent
    by=labels(o,stage,dk)
    ts=rows(b/stage/'people.jsonl')
    assert len(by)==72 and len(ts)==12 and len({facts(t)[0] for t in ts})==12
    metrics=['linked','checked','explicit','ok','assume','history','risk','math','direct','no_step','limit','unclear']
    table={}
    for k in NAMES:
        for t in ts:
            v=by[t['i'],k]
            assert v['q']==facts(t)[0]
            v['explicit']=bool(explicit(t,v['text']))
            v['checked']=bool(v['ok'] and v['explicit'])
            v['linked']=bool(v['use'] and v['checked'])
            v['risk']=v['history'] or v['assume']
            add(o/'all.jsonl',v)
        table[k]={tag:sum(bool(by[t['i'],k][tag]) for t in ts) for tag in metrics}
        print(k,table[k],flush=True)
    tests={};gain={}
    for arm in NAMES:
        if arm=='live':continue
        a,z=table['live'],table[arm]
        tests[arm]=dict(linked=a['linked']>=z['linked']+2,checked=a['checked']>=z['checked'],complete=not (a['unclear'] or z['unclear']),
                        **{k:a[k]<=z[k] for k in ['risk','history','assume','math','direct']})
        diff={}
        for name in metrics:
            pairs=[(t['i'],int(by[t['i'],'live'][name])-int(by[t['i'],arm][name])) for t in ts]
            diff[name]=dict(up=[i for i,x in pairs if x==1],down=[i for i,x in pairs if x==-1])
        gain[arm]=diff
    write(o/'summary.json',dict(table=table,tests=tests,passed=all(all(x.values()) for x in tests.values()),gains=gain,
                                 sha=digest(o/'all.jsonl')))

def view(o,stage,report):
    b=o.parent;ts=rows(b/stage/'people.jsonl')
    assert digest(b/report/'all.jsonl')==read(b/report/'summary.json')['sha']
    by={(v['i'],v['name']):v for v in rows(b/report/'all.jsonl')}
    panels=[]
    for t in ts:
        i=t['i'];h=context(elements(t));tags=[]
        for k,z in NAMES.items():
            v=by[i,k]
            if k in ('parent','fixed','rank'):h+='<section style="grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr))">'
            title=('有效联系' if v['linked'] else '整稿通过' if v['checked'] else '未通过')
            h+=card(z,v['text'],v['reason'],title+'　'+v['code'])
            if k in ('uniform','shuffle','live'):h+='</section>'
        if by[i,'live']['linked']:tags.append('accepted')
        if by[i,'live']['text']!=by[i,'rank']['text']:tags.append('changed')
        if by[i,'live']['math']:tags.append('error')
        panels.append(dict(title=f"学生 {i}　题 {facts(t)[0]}",filter=tags,html=h))
    o.mkdir()
    page(o,'三轮辅导对照.html','重新收集导师错稿，教学改善了吗？','12 名学生，12 道题，6 组各独立读出。同人同文复用附加盲审判定。可展开旧记录复核。',panels,
        dict(accepted='新错稿组有有效联系',changed='与只重算权重的回复不同',error='新错稿组有数学错误'))

def run(o,src):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    b=o.parent
    audit(o,src)
    campus(lambda:judge(b/'judge01',o.name))
    report(b/'report01',o.name,'judge01')
    view(b/'view01',o.name,'report01')
    ledger(b/'usage01')
    print('DONE',flush=True)

if __name__=='__main__':main(run)
