"""Paired checks on matched public replies, isolated from the prefix task."""
from .panel import *
import random, statistics as st, hashlib
from ...tutor_repair.task import status,split,H,q
from collections import defaultdict,Counter
ARMS=['uniform','vocab','binary']
def meanq(keys,d):
    counts=Counter(keys)
    return sum(x/counts[k] for k,x in zip(keys,d,strict=True))/len(counts)
def run(out,audit):
    out.mkdir()
    receipt=read(BASE/audit/'verified.json')
    o=BASE/receipt['stage']/'result'
    assert receipt['done']==sha(o/'done.json') and receipt['stage'].startswith('fit')
    p=BASE/'panel01'
    assert receipt['panel']==sha(p/'manifest.json')
    for f,d in read(o/'done.json')['hashes'].items():assert sha(o/f)==d
    train,probe,dev=[rows(p/(k+'.jsonl')) for k in ('train','probe','dev')]
    old=GATE/'audit_full01'
    assert read(old/'verified.json')['hashes']['paired.jsonl']==sha(old/'paired.jsonl')
    baseline=rows(old/'paired.jsonl')
    answers=[rows(o/(a+'_dev.jsonl')) for a in ARMS[1:]]
    selected={x['id'] for x in rows(OLD/'dev.jsonl')}
    rng=random.Random(1217)
    paired=[];review=[]
    for i,(x,b,v,w) in enumerate(zip(dev,baseline,*answers,strict=True),1):
        assert x['id']==b['id']==v['id']==w['id']
        rec=dict(id=x['id'],number=i,q=x['q'],review=x['id'] in selected)
        grouped=defaultdict(list)
        for a,t in zip(ARMS,[b['uniform'],v,w],strict=True):
            text=t['text'] if a=='uniform' else t['content']
            n=t['n'] if a=='uniform' else len(t['tokens'])
            flags=status(x,text)
            assert all(t[k]==val for k,val in flags.items())
            rec[a]=dict(**flags,text=text,n=n,cap=n==192,empty=not text)
            grouped[text].append(a)
        paired.append(rec)
        add(out/'paired.jsonl',rec)
        if rec['review']:
            assert 'image_' not in split(x)[0]
            entries=list(grouped)
            rng.shuffle(entries)
            for j,t in enumerate(entries):
                key=str(i)+'abc'[j]
                digest=hashlib.sha256(t.encode()).hexdigest()
                review.append(key)
                add(out/'blind.jsonl',dict(key=key,question=split(x)[0].split('知识点:')[0],text=t,sha=digest))
                add(out/'links.jsonl',dict(key=key,arms=grouped[t],sha=digest))
    assert sum(x['review'] for x in paired)==38
    summary={a:{k:sum(x[a][k] for x in paired) for k in ('empty','cap','safe','wrong','outside','silent','eligible','n')} for a in ARMS}
    for a,b in [('vocab','uniform'),('binary','uniform'),('binary','vocab')]:
        summary[a+'-'+b]=dict(same=sum(x[a]['text']==x[b]['text'] for x in paired),
            gains=sum(x[a]['safe'] and not x[b]['safe'] for x in paired),
            losses=sum(x[b]['safe'] and not x[a]['safe'] for x in paired))
    fixed=[rows(o/(tag+'.jsonl')) for tag in ('batch_parent','vocab_reload','binary_reload')]
    for i,(x,*obs) in enumerate(zip(train+probe,*fixed,strict=True)):
        assert all(x['id']==r['id'] and r['target']==x['tokens'][x['pivot']] for r in obs)
        add(out/'margins.jsonl',dict(id=x['id'],q=x['q'],train=i<32,**dict(zip(ARMS,obs))))
    metrics={}
    for key,g in [('train',True),('probe',False)]:
        s=[x for x in rows(out/'margins.jsonl') if x['train']==g]
        questions=[x['q'] for x in s]
        metrics[key]=dict(n=len(s),questions=len(set(questions)))
        for a in ARMS:
            margins=[x[a]['margin'] for x in s]
            metrics[key][a]=dict(margin=meanq(questions,margins),win=meanq(questions,[z>0 for z in margins]),
                nwin=sum(z>0 for z in margins),ties=sum(z==0 for z in margins),
                top1=meanq(questions,[x[a]['top']==x[a]['target'] for x in s]),ce=meanq(questions,[x[a]['ce'] for x in s]))
    print(summary,metrics,len(review))
    save(out/'stats.json',dict(public=summary,forced=metrics,review=len(review),api=0))
    save(out/'done.json',dict(code=sha(__file__),source=sha(BASE/audit/'verified.json'),rule=sha(BASE/'复核口径.md'),
        hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
