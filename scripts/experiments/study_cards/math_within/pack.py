"""Lock a score-independent subset of previously generated replies."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,random
from ..citation_value.pack import BASE as CV,TB,sha,save,load,read,write,verify,status,key,sources,mentioned
from ...tutor_repair.task import split
BASE=CV.parent/'math_within_20261217_r1'
GATE=CV.parent/'evidence_gate_20261216_r1'

def run(out):
    out.mkdir()
    prior=CV/'pack01'
    meta=verify(prior)
    assert meta['sources']=={k:dict(sha=sha(p),batch=b,file=str(p)) for k,p,b in sources()}
    assert {v['batch'] for v in meta['sources'].values()}=={4}
    p=TB/'full_panel01/dev.jsonl'
    assert sha(p)==sha(GATE/'full_panel01/dev.jsonl')==load(p.parent/'manifest.json')['files']['dev.jsonl']
    dev=read(p)
    assert verify(GATE/'math_labels01')['api']==0
    excluded={dev[v['number']-1]['q'] for v in read(GATE/'math_labels01/rows.jsonl')}
    assert len(excluded)==20
    group=defaultdict(lambda:defaultdict(list))
    pool={}
    raw=read(prior/'rows.jsonl')
    assert sum(len(x['sources']) for x in raw)==1960
    for x in raw:
        i=x['number'];d=dev[i-1];q=d['q']
        assert (x['q'],x['id'],x['digest'])==(q,d['id'],key(x['text']))
        cur=split(d)[0]
        if q in excluded or 'image_' in cur:continue
        pool.setdefault(q,set()).add(i)
        z=status(d,x['text'])
        if not z['safe'] or set(z['refs'])!=mentioned(x['text'])-{q}:continue
        group[q][(i,tuple(z['refs']))].append(x)
    rng=random.Random(1217)
    docs=[];links=[];account=[]
    for q in sorted(pool):
        choices=[(k,z) for k,z in sorted(group[q].items()) if len(z)>=2]
        rec=dict(q=q,people=len(pool[q]),eligible=len(choices),sample=0)
        account.append(rec)
        if not choices:continue
        (i,refs),rows=rng.choice(choices)
        picks=rng.sample(rows,min(3,len(rows)))
        rec.update(sample=len(picks),number=i,count=len(rows))
        for j,t in enumerate(picks):
            label=str(i)+'abc'[j]
            link=dict(label=label,digest=t['digest'],number=i,q=q,n=t['n'],refs=list(refs),sources=t['sources'])
            links.append(link)
            docs.append(dict(label=label,digest=t['digest'],question=split(dev[i-1])[0],text=t['text']))
    assert len(pool)==43 and len({x['label'] for x in docs})==len(docs)
    write(out/'drafts.jsonl',docs);write(out/'links.jsonl',links);write(out/'flow.jsonl',account)
    save(out/'done.json',dict(api=0,seed=1217,excluded=sorted(excluded),plan=sha(BASE/'预案.md'),code=sha(Path(__file__)),
         previous=sha(GATE/'math_labels01/done.json'),source=sha(prior/'done.json'),hashes={p.name:sha(p) for p in out.iterdir()}))
    print(len(docs),sum(map(len,pool.values())),Counter(x['sample'] for x in account),sha(out/'drafts.jsonl'))
if __name__=='__main__':run(BASE/sys.argv[1])
