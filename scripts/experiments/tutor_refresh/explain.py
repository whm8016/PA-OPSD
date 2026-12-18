"""Locate the first unsupervised ... supervised divergence. Keep actual generated tokens."""
from .review import *
import math
def common(a,y):
    return next((i for i,(u,v) in enumerate(zip(a,y)) if u!=v),min(len(a),len(y)))
def run(o,phase):
    o.mkdir();b=o.parent
    tok=Tokenizer.from_file(str(TOK))
    src=b/'fit01_in'
    ts=rows(src/'train.jsonl')
    pre={t['i']:t for t in ts}
    report={};totals=[]
    for r in [2,3]:
        f=b/'read01'/f'refresh_round{r}.jsonl';review=read(b/f'review{r}.json')
        assert digest(f)==read(b/'send01/receipt.json')['files'][f.name]
        vals=rows(f);new=check(ts,f,review,tok)
        changed=0
        for u,t,x in zip(ts,new,vals,strict=True):
            k=next((k for k,z in enumerate(t['traces']) if z!=u['traces'][k]),None)
            y=x['tokens'];g=t['traces'][0];z=g['prefix']+g['step'];m=common(z,y)
            first=tok.decode(y[:m])
            stats=dict(i=t['i'],r=r,notes=review['notes'][str(t['i'])],text=x['content'],id=t['id'],
                       gold=tok.decode(z),common=m,prefix=first,common_end=m==len(z),slot=k)
            if k:
                p=t['traces'][k]
                assert len(p['prefix'])>=m
                changed+=len(p['step'])
                stats.update(previous=u['traces'][k]['target'],now=p['target'],n=len(p['step']),offset=len(p['prefix']),
                             conditioned_on=tok.decode(p['prefix']),delay=len(p['prefix'])-m)
            add(o/'timeline.jsonl',stats)
        report[str(r)]=changed
        ts=new
        for t in ts:
            for j,z in enumerate(t['traces']):
                if z!=pre[t['i']]['traces'][j]:totals.append(len(z['step']))
    report.update(swapped=sum(totals),effective_fraction=sum(totals)/435)
    if phase=='after':
        assert read(b/'audit_fit01/passed.json')['passed']
        d=b/'fit01/result'
        actual=rows(d/'actual.jsonl')
        for a,v in zip(actual,rows(d/'grad.jsonl'),strict=True):
            for j,trace in enumerate(a['traces']):
                old=pre[a['i']]['traces'][j]
                if trace['prefix']==old['prefix'] and trace['step']==old['step']:continue
                assert j>0
                g=v['grad'][j];nll=v['nll']
                w=v['scale']*.25/(1+math.exp(nll[j]-nll[0]))
                add(o/'effects.jsonl',dict(arm=a['tag'],step=a['step'],i=a['i'],slot=j,label=trace['target'],n=len(trace['step']),
                   loss_scale=-w,scale_per_token=-w/len(trace['step']),measured_gradient=math.sqrt(sum(u*u for u in g)),shift=v['shift']))
        log=rows(o/'effects.jsonl')
        assert sum(z['n'] for z in log if z['arm']=='refresh')==sum(totals)
        assert all(z['measured_gradient']>0 for z in log)
        report.update(once=sum(z['n'] for z in log if z['arm']=='once' or z['step']<=4),trace=digest(o/'effects.jsonl'))
    print(report)
    write(o/'report.json',report)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
