"""Mask new drafts and preserve unmodified, per-learner evidence for all three snapshots."""
from .panel import *
from ..batch_cross.panel import PIV,verify
from collections import defaultdict,Counter
import hashlib,random,statistics
from os.path import commonprefix
from ...tutor_repair.task import status
ARMS=('parent','repair','preserve')
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def run(out):
    out.mkdir()
    p=BASE/'panel01'
    v=read(BASE/'audit_fit01/verified.json')
    o=BASE/v['stage']/'result'
    assert v['ok'] and v['done']==digest(o/'done.json')
    checked(o)
    checked(SOURCE/'fit01/result')
    checked(SOURCE/'results01')
    assert digest(PIV/'overall01/combined.jsonl')=='c168cd2d9943a9f35e09833ecc82c58b6a07da2a54ca5da577b4a654d68a414c'
    archived={z['id']:z for z in rows(PIV/'overall01/combined.jsonl')}
    drafts=[rows(SOURCE/'fit01/result/u16.jsonl')]+[rows(o/(k+'_dev.jsonl')) for k in ARMS[1:]]
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    rng=random.Random(1217)
    new=[];data=[];reused=0
    for i,(x,a,*obs) in enumerate(zip(rows(p/'dev.jsonl'),rows(SOURCE/'results01/paired.jsonl'),*drafts,strict=True),1):
        assert x['id']==a['id'] and a['number']==i and x['q']==a['q']
        assert obs[0]['content']==a['u16']['text']
        q=split(x)[0]
        assert a['math']==('image_' not in q)
        known=defaultdict(set)
        if a['math']:
            for k in ('u4','t4','u16','t16'):known[a[k]['text']].add(a[k]['code'])
            for k in ('uniform','binary','vocab'):
                y=archived[x['id']][k]
                known[y['text']].add(y['mark'])
            assert all(len(v)==1 for v in known.values())
        unknown=defaultdict(list)
        rec=dict(number=i,id=x['id'],q=a['q'],math=a['math'])
        for k,y in zip(ARMS,obs,strict=True):
            verify(t,x,y)
            text=y['content']
            label=next(iter(known[text])) if text in known else None
            if a['math']:
                if not label:unknown[text].append(k)
                elif k!='parent':reused+=1
            rec[k]=dict(text=text,code=label,n=len(y['tokens']),cap=len(y['tokens'])==192,
                        empty=not text,**status(x,text))
        for txt,arms in unknown.items():
            assert 'parent' not in arms
            new.append((i,q.split('知识点')[0],txt,arms))
        data.append(rec)
        add(out/'paired.jsonl',rec)
    assert len(data)==140 and sum(x['parent']['code']=='P' for x in data)==30
    assert sum(len(z[-1]) for z in new)+reused==172
    rng.shuffle(new)
    for i,(n,q,txt,arms) in enumerate(new,1):
        add(out/'blind.jsonl',dict(key=i,question=q,text=txt,sha=sha(txt)))
        add(out/'links.jsonl',dict(key=i,number=n,arms=arms,sha=sha(txt)))
    stats={a:{k:sum(x[a][k] for x in data) for k in ('safe','silent','outside','wrong','conflict','cap','empty')} for a in ARMS}
    write(out/'stats.json',dict(stats=stats,reused=reused,new=len(new),slots=172-reused))
    print(stats,reused,len(new),digest(out/'blind.jsonl'))
    write(out/'done.json',dict(api=0,source=v['done'],entry=digest(__file__),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
