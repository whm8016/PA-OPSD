"""Verify four cells, freeze early divergence, and mask new text-only replies."""
from .reach import point,stats
from .panel import *
from os.path import commonprefix
import hashlib,random,statistics as st
from collections import defaultdict,Counter
ARMS=['u4','t4','u16','t16']
PAIRS=[('u4','u16'),('t4','t16'),('u4','t4'),('u16','t16')]
def summarize(data):
    report={}
    for a in ARMS:
        report[a]={key:sum(x[a][key] for x in data) for key in ('safe','wrong','outside','silent','cap','empty')}
    for a,b in PAIRS:
        lengths=[x['common'][a+b] for x in data]
        report[a+b]=dict(same=sum(x[a]['text']==x[b]['text'] for x in data),
            median=st.median(lengths),early=sum(i<16 for i in lengths),
            refs_same=sum(x[a]['refs']==x[b]['refs'] for x in data),
            gains=sum(x[b]['safe'] and not x[a]['safe'] for x in data),
            losses=sum(x[a]['safe'] and not x[b]['safe'] for x in data))
    return report
def run(out):
    out.mkdir()
    r=read(BASE/'audit_fit01/verified.json')
    o=BASE/r['stage']/'result'
    assert r['ok'] and r['done']==digest(o/'done.json')
    checked(o)
    assert digest(PIV/'overall01/combined.jsonl')=='c168cd2d9943a9f35e09833ecc82c58b6a07da2a54ca5da577b4a654d68a414c'
    old={x['id']:x for x in rows(PIV/'overall01/combined.jsonl')}
    src=[RAW['u4'],RAW['t4'],o/'u16.jsonl',o/'t16.jsonl']
    probe={x['id']:x for x in rows(PIV/'panel01/probe.jsonl')}
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    rng=random.Random(1217)
    masked=[];paired=[];test=defaultdict(list)
    for n,(x,*obs) in enumerate(zip(rows(BASE/'panel01/dev.jsonl'),*(rows(f) for f in src),strict=True),1):
        q=split(x)[0];sid=x['id'];math='image_' not in q
        rec=dict(id=sid,q=x['q'],number=n,math=math,common={})
        assert (sid in old)==math
        ys=dict(zip(ARMS,obs))
        known=defaultdict(set)
        if math:
            for k in ['uniform','binary','vocab']:
                v=old[sid][k];known[v['text']].add(v['mark'])
            assert all(len(v)==1 for v in known.values())
        unknown=defaultdict(list)
        for a,y in ys.items():
            verify(t,x,y)
            text=y['content']
            if math and a.endswith('4'):assert text==old[sid]['uniform' if a=='u4' else 'binary']['text']
            code=next(iter(known[text])) if text in known else None
            rec[a]=dict(text=text,n=len(y['tokens']),empty=not text,cap=len(y['tokens'])==192,code=code,**status(x,text))
            if math and not code:unknown[text].append(a)
            if sid in probe:
                m=point(probe[sid],y,t)
                test[a].append(m)
                add(out/(a+'_reach.jsonl'),m)
        for a,b in PAIRS:rec['common'][a+b]=len(commonprefix([ys[a]['tokens'],ys[b]['tokens']]))
        for text,arms in unknown.items():
            masked.append((n,q.split('知识点:')[0],text,arms))
        paired.append(rec)
        add(out/'paired.jsonl',rec)
    assert len(paired)==140 and sum(x['math'] for x in paired)==86
    rng.shuffle(masked)
    for i,(n,q,text,arms) in enumerate(masked,1):
        sig=hashlib.sha256(text.encode()).hexdigest()
        add(out/'blind.jsonl',dict(key=i,question=q,text=text,sha=sig))
        add(out/'links.jsonl',dict(key=i,number=n,arms=arms,sha=sig))
    report=dict(count=len(masked),paired=summarize(paired),forced={a:stats(test[a]) for a in ARMS})
    print(report,digest(out/'blind.jsonl'))
    write(out/'stats.json',report)
    write(out/'done.json',dict(api=0,entry=digest(__file__),source=digest(o/'done.json'),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
