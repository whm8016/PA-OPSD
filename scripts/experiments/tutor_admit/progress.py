"""Check model lineage, teacher-mark sensitivity, loss exposure and expenditure."""
from .prepare import *
from .analysis import load_scores
from .official import DIMS
from .dk import P
import math
from collections import defaultdict
def lineage(o):
    b=o.parent;o.mkdir();pool=rows(b/'bank02/train.jsonl')
    route=defaultdict(list);student=[]
    for r in range(1,4):
        stem='cycle%02d'%r;stage=b/stem;src=b/(stem+'_in');z=read(src/'manifest.json')
        result=read(b/('audit_'+stem)/'ok.json')
        assert result['passed'] and result['inputs']==digest(src/'manifest.json')
        assert digest(stage/'session.py')==digest(b/'cycle01/session.py')
        assert z['code']['worker.py']==digest(b/'short02/worker.py')
        assert pool==rows(src/'train.jsonl')
        steps=rows(stage/'result/steps.jsonl')
        shared={};groups={}
        for a,v in z['arms'].items():
            if r>1:
                prev=b/('cycle%02d'%(r-1))/'result'
                name='live' if r==2 and a=='fixed' else a
                assert v['prior']==read(prev/(name+'_receipt.json'))
                assert v['prior']['count']==12*(r-1)
            for row in [x for x in steps if x['tag']==a]:
                sig=(row['ids'],row['labels'],row['lr'])
                assert shared.setdefault(row['j'],sig)==sig
            coeff={x['i']:x for pair in v['batches'] for x in pair}
            assert len(coeff)==24
            h=sum(w['mass'] for w in coeff.values())/24
            for i,x in coeff.items():route[a,i].append(x['mode'])
            gains=result['receipts'][a]
            assert gains['count']==r*12 and gains['tokens']==2335
            groups[a]=dict(history=h,delta=gains['delta'],effective=gains['effective'],err=gains['err'],sha=gains['sha'],empty=gains['empty'])
        assert len(shared)==12
        assert Counter(v[-1] for (a,i),v in route.items() if a=='perm')==Counter(v[-1] for (a,i),v in route.items() if a=='live')
        if r==1:
            for t in pool:route['fixed',t['i']].append(route['live',t['i']][0])
        student.append(groups)
    assert len(route)==96 and all(len(v)==3 and (a!='fixed' or len(set(v))==1) for (a,i),v in route.items())
    out={}
    for t in pool:
        i=t['i'];path=route['live',i];r=[]
        for j in [1,2,3]:
            d,=[z for z in rows(b/('route%02d'%j)/'decisions.jsonl') if z['i']==i]
            marks=[x for x in rows(b/('feedback%02d'%j)/'items.jsonl') if x['i']==i]
            assert len(marks)==3 and d['mode']==path[j-1]==choose(*d['codes'])
            r.append(dict(feedback=marks,mode=path[j-1]))
        out[i]=dict(i=i,q=facts(t)[0],source=elements(t),target=[t['history'],t['hint']],rounds=r)
        add(o/'examples.jsonl',out[i])
    report=dict(arms=student,changes=[sum(path[j]!=path[j-1] for (a,i),path in route.items() if a=='live') for j in [1,2]],
                altered=sum(len(set(path))>1 for (a,i),path in route.items() if a=='live'),
                grad_max=max(u['err'] for step in student for u in step.values()),sha=digest(o/'examples.jsonl'))
    write(o/'report.json',report)
    print(report['changes'],report['altered'],report['grad_max'])
def trajectory(o,*names):
    b=o.parent;o.mkdir();by,cost=load_scores(b,names)
    ts=rows(b/'bank02/dev.jsonl')[:16]
    scores={}
    for g in ['live','fixed','once','perm']:
        table=[]
        for r in range(4):
            name=g+str(r) if r in [1,2] else g if r else 'parent'
            if name=='fixed1':name='live1'
            values=[by[t['i'],name]['score'] for t in ts]
            totals=sum(v['avg'] for v in values if v);missing=values.count(None)
            table.append(dict(n=16-missing,mean=totals/(16-missing) if missing<16 else None,
                bounds=[(totals+x*missing)/16 for x in [1,5]]))
        scores[g]=table;print(g,[(x['n'],x['mean']) for x in table])
    write(o/'report.json',dict(n=16,ids=[t['i'] for t in ts],curves=scores))
def ledger(o):
    o.mkdir();b=o.parent
    total=Counter();records=[]
    for config in sorted(b.glob('*/config.json')):
        d=config.parent;c=read(config)
        if c.get('url',c.get('endpoint'))!=P.url:continue
        assert c['model']==P.model
        logs=rows(d/('calls.jsonl' if 'endpoint' in c else 'log.jsonl'))
        assert len(logs)==len(rows(d/'attempts.jsonl'))
        z=read(d/'done.json') if (d/'done.json').exists() else {}
        if z:assert z['calls']==len(logs)
        counts=Counter(calls=len(logs),unmetered=sum(not x.get('usage') for x in logs),rl=sum(x.get('status')==429 for x in logs))
        for k in ['prompt_tokens','completion_tokens','total_tokens']:
            counts[k]+=sum((x.get('usage') or {}).get(k,0) for x in logs)
            if z:assert z['usage'][k]==counts[k]
        row=dict(stage=d.name,mode='Content' if 'endpoint' in c else 'research',finished=bool(z),failed=z.get('failed'),**counts)
        add(o/'tasks.jsonl',row);records.append(row);total.update(counts)
    result=dict(endpoint=P.url,model=P.model,all=dict(total),stages=records)
    write(o/'report.json',result);print(result['all'],[x['stage'] for x in records])
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
