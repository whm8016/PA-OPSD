"""Deduplicate by problem and literal response, hide source, and freeze codes before revealing arms."""
from .common import *
from .stats import delta
import secrets
from collections import Counter
def key(x):return (x['q'],x['content'])

def run(out,mode,source,*arguments):
    if mode=='hide':
        gate=read(use(source,'verified.json'))
        assert gate['passed'] and gate['mode']=='reader_full'
        data=rows(use(source,'samples.jsonl'))
        pool=sorted({key(v) for v in data})
        secrets.SystemRandom().shuffle(pool)
        lookup={v['q']:v['body'] for v in rows(use('roles02','samples.jsonl'))}
        rows0=[dict(n=j+1,body=lookup[q],content=msg) for j,(q,msg) in enumerate(pool)]
        lines(out/'samples.jsonl',rows0)
        lines(out/'mapping.jsonl',[dict(n=j+1,q=q,content=msg) for j,(q,msg) in enumerate(pool)])
        write(out/'verified.json',dict(n=len(rows0),source=source,api=0,mode=mode))
        print('Unique responses',len(rows0),'logical',len(data))
        return
    gate=read(use(source,'verified.json'))
    if mode=='lock':
        assert gate['mode']=='hide'
        labels=read(ROOT/arguments[0])
        assert all(set(y)=={'n','code','why'} for y in labels)
        assert [y['n'] for y in labels]==list(range(1,1+gate['n']))
        for y in labels:
            assert re.fullmatch('[GOEUB][01]',y['code']) and len(y['why'])>=2
        lines(out/'samples.jsonl',labels)
        write(out/'verified.json',dict(source=source,mode=mode,n=len(labels),api=0,read=sha(use(source,'samples.jsonl')),
              labels=sha(out/'samples.jsonl')))
        print('Codes locked',len(labels))
        return
    assert mode=='reveal' and gate['mode']=='lock'
    hidden=gate['source'];raw=read(use(hidden,'verified.json'))['source']
    armnames=read(use(raw,'verified.json'))['arms']
    bykey={}
    for left,right in zip(rows(use(hidden,'mapping.jsonl')),rows(use(source,'samples.jsonl')),strict=True):
        assert left['n']==right['n']
        bykey[key(left)]=right
    coded=[]
    byuser={}
    for t in rows(use(raw,'samples.jsonl')):
        y=bykey[key(t)];code=y['code']
        g=dict(**t,code=code,why=y['why'],entry=y['n'],progress=code[0] in 'GB',error=code[0] in 'EB',
                leak=bool(int(code[1])),uncertain=code[0]=='U',good=bool(code=='G0' and t['stop'] and t['content'].strip()))
        coded.append(g)
        byuser.setdefault(g['u'],dict(q=g['q'],cluster=g['cluster'],u=g['u']))[g['arm']]=g
    lines(out/'samples.jsonl',coded)
    humans=list(byuser.values())
    assert len(humans)==29 and all(all(a in t for a in armnames) for t in humans)
    stats={}
    for a in armnames:
        group=[t[a] for t in humans]
        stats[a]=dict(**{k:sum(z[k] for z in group) for k in ['good','progress','error','leak','uncertain','stop']},
             n=len(group),codes=Counter(x['code'] for x in group))
    ds={}
    for left in armnames:
        for right in armnames:
            if left==right:continue
            d=delta(humans,lambda t:t[left]['good'],lambda t:t[right]['good'])
            d['same_reply']=sum(t[left]['content']==t[right]['content'] for t in humans)
            d['same_plan']=sum(t[left]['plan']==t[right]['plan'] for t in humans)
            ds[left+'-'+right]=d
    write(out/'stats.json',dict(stats=stats,diff=ds))
    write(out/'verified.json',dict(mode=mode,labels=source,source=raw,n=len(humans),api=0,arms=armnames))
    print(stats,ds['live-fixed'])
