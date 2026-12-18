"""Paired admission decision: swap labels only for whole current-question pairs."""
from .plan import *
from ..tutor_separate.score import grade
from ..tutor_repair.task import REF as refs
import itertools,hashlib,statistics
def p_exact(ds):
    counts=Counter({0:1})
    for x in ds:
        old=counts;counts=Counter()
        for v,n in old.items():
            counts[v+x]+=n;counts[v-x]+=n
    return sum(n for v,n in counts.items() if abs(v)>=abs(sum(ds)))/(1<<len(ds))
def admission(r):
    f=r['pair'];tests={}
    for k in ['plain','rule']:
        u=r[k]
        tests[k]=dict(gain=f['ok']>=4+u['ok'],use=f['use']>u['use'],joint=f['joint']>u['joint'],
            **{m:f[m]<=u[m] for m in ['math','assume','history','direct','copy']})
    tests['isolate']={k:f['ok']>r[k]['ok'] for k in ['positive','action','block']}
    return dict(tests=tests,passed=all(all(d.values()) for d in tests.values()))
def summarize(pairs,by):
    ids=[i for p in pairs for i in p['ids']]
    out={}
    for k in ARMS:
        replies=[by[i,k] for i in ids]
        z={name:sum(t[name] for t in replies) for name in [*grade('O'),'copy','limit','empty','outside','private']}
        flags=lambda m:[int(all(by[i,k][m] for i in p['ids'])) for p in pairs]
        z.update(n=len(ids),joint=sum(flags('ok')),specific=sum(flags('private')),joint_use=sum(flags('use')),
                 avg=statistics.mean(t['n'] for t in replies),loose=sum(t['ok'] or t['code']=='A' for t in replies),
                 equal=sum(by[i,'pair']['text']==by[i,k]['text'] for i in ids))
        for m in ['ok','assume','math','use','history','private']:
            ds=[sum(by[i,'pair'][m]-by[i,k][m] for i in p['ids']) for p in pairs]
            gain=[i for i in ids if by[i,'pair'][m] and not by[i,k][m]]
            loss=[i for i in ids if not by[i,'pair'][m] and by[i,k][m]]
            z[m+'_diff']=dict(gain=gain,loss=loss,ds=ds,p=p_exact(ds))
        out[k]=z
    return out
def run(o):
    b=o.parent;o.mkdir();a=b/'audit_fit02'
    z=read(a/'passed.json');assert z['passed'] and z['blind']==digest(a/'blind.jsonl') and z['links']==digest(a/'links.jsonl')
    bank={str(x['j']):x for x in rows(a/'blind.jsonl')}
    labels=read(b/'marks.json');assert set(bank)==set(labels)
    panel,pairs=select();people={x['i']:x for x in panel}
    unique={i:set(u) for p in pairs for i,u in zip(p['ids'],p['private'],strict=True)}
    by={}
    for item in rows(a/'links.jsonl'):
        i=item['i'];person=people[i];key=str(item['j']);doc=bank[key];y=doc['text']
        assert doc['i']==i and doc['key']==item['key']==hashlib.sha256((person['id']+'|'+y).encode()).hexdigest()
        code,reason,*link=labels[key];flags=grade(code)
        assert reason.strip() and flags['use']==bool(link)
        hist=facts(person)[1]|facts(person)[2]
        assert set(link)<=hist and set(link)<=set(refs.findall(y)),(key,link,hist)
        if flags['ok']:assert set(refs.findall(y))&hist and not item['copy']
        t=dict(item,text=y,q=doc['q'],code=code,reason=reason,link=link,private=bool(set(link)&unique[i]),**flags)
        by[i,item['name']]=t;add(o/'items.jsonl',t)
    assert len(by)==180
    groups={'full':pairs,'same':[p for p in pairs if p['same_diagnosis']],'novel':[p for p in pairs if not p['seen']]}
    tables={name:summarize(ps,by) for name,ps in groups.items()}
    gate=admission(tables['full'])
    for name,r in tables.items():print(name,[(a,t['n'],t['ok'],t['use'],t['joint'],t['specific'],t['math'],t['history'],t['assume'],t['direct'],t['copy']) for a,t in r.items()])
    for k,r in tables['full'].items():print(k,r['ok_diff'])
    print('gate',gate)
    write(o/'results.json',dict(tables=tables,gate=gate,marks=digest(b/'marks.json'),items=digest(o/'items.jsonl')))
if __name__=='__main__':run(Path(sys.argv[1]))
