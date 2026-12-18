"""Compare intervention against plain and against a matched external review."""
from .prepare import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.explicit import status as explicit
from ..tutor_admit.analysis import paired
from ..tutor_admit.lesson import page,context,card
def holm(p):
    adj={};last=0.
    for j,k in enumerate(sorted(p,key=p.get)):
        last=min(1.,max(last,(len(p)-j)*p[k]))
        adj[k]=last
    return adj
def screen(v,u,gain,n):
    rules=dict(gain=v['valid_pass']>=u['valid_pass']+gain,relation=v['linked']>=u['linked'],
        enough=min(v['n']-v['unclear'],u['n']-u['unclear'])>=n-1,
        **{f:v[f]<=u[f] for f in ('math','direct','history','assume')})
    return dict(checks=rules,candidate=all(rules.values()))
def report(o,stage,dk):
    ts=rows(o.parent/stage/'people.jsonl')
    by=labels(o,stage,dk)
    if stage=='audit_fit06':
        old=o.parent/'report03'
        assert read(old/'summary.json')['sha']==digest(old/'full.jsonl')
        assert ts==rows(o.parent/'audit_fit03/people.jsonl')
        raw={x['i']:x for x in rows(old/'full.jsonl') if x['name']=='plain'}
        for t,x in zip(ts,rows(o.parent/'fit01/result/gate.jsonl'),strict=True):
            prev=raw[t['i']]
            assert prev['text']==x['content'] and x['id']==t['id']
            by[t['i'],'plain']=dict(prev,reused='report03')
    table=stats(by)
    assert len(by)==len(ts)*len(table) and len({t['id'] for t in ts})==len(ts)
    for k,v in table.items():
        for t in ts:
            x=by[t['i'],k]
            x['explicit']=explicit(t,x['text'])
            x['valid_pass']=bool(x['explicit'] and x['ok'])
            x['linked']=bool(x['valid_pass'] and x['use'])
            add(o/'full.jsonl',x)
        for f in ('explicit','valid_pass','linked'):v[f]=sum(by[t['i'],k][f] for t in ts)
        print(k,*[v[f] for f in ('valid_pass','linked','assume','math','history','direct','limit','unclear')])
    diffs={};gates={}
    if stage in ('audit_fit03','audit_fit06'):
        assert ts==data(o.parent)['gate'] and len(ts)==16
        pairs=[('generic','plain'),('skill','plain'),('skill','generic')]
    else:
        assert stage=='audit_fit05' and ts==data(o.parent)['reserve'] and len(ts)==12
        pairs=[('skill','generic'),('skill','plain'),('generic','plain')]
    for k,base in pairs:
        name=k+'-'+base
        ds={f:paired([(facts(t)[0],int(by[t['i'],k][f])-int(by[t['i'],base][f])) for t in ts]) for f in ['valid_pass','linked','assume','math','history','direct']}
        diffs[name]=ds
        if stage in ('audit_fit03','audit_fit06'):gates[name]=screen(table[k],table[base],4 if base=='plain' else 2,16)
        else:gates[name]=screen(table[k],table[base],1,12)
        print(name,ds['valid_pass'])
    adj=holm({k:diffs[k]['valid_pass']['p'] for k in list(diffs)[:3 if stage=='audit_fit05' else 2]})
    write(o/'summary.json',dict(arms=table,comparisons=diffs,adjusted=adj,gates=gates,sha=digest(o/'full.jsonl')))
    print(gates,adj)
def view(o,stage,src):
    b=o.parent;ts=rows(b/stage/'people.jsonl');z=read(b/src/'summary.json')
    assert z['sha']==digest(b/src/'full.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'full.jsonl')}
    o.mkdir();panels=[];filters={}
    names=dict(plain='普通输入',generic='通用审稿',skill='审稿加经验')
    if stage=='audit_fit05':names=dict(plain='父代',generic='无卡训练后',skill='加卡训练后')
    for t in ts:
        i=t['i'];html=context(elements(t));tags=[]
        for k in sorted(z['arms'],key=lambda k:k!='plain'):
            x=by[i,k];html+=card(names.get(k,k),x['text'],x['reason'],('通过' if x['valid_pass'] else '未过')+' · '+x['code'])
        for name in z['comparisons']:
            k,base=name.split('-');diff=int(by[i,k]['valid_pass'])-int(by[i,base]['valid_pass'])
            if diff:
                tag=name+('up' if diff>0 else 'down');tags.append(tag)
                filters[tag]=names.get(k,k)+'比'+names.get(base,base)+('好' if diff>0 else '差')
        panels.append(dict(title=f"训练池 {i}　·　题 {facts(t)[0]}",html=html,filter=tags))
    page(o,'原稿.html','导师自己的草稿与审阅结果',f"{len(ts)} 名学生 · 附加盲审与题号正误核查。保留原始评分及未过样本。",panels,filters)
if __name__=='__main__':{'report':report,'view':view}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
