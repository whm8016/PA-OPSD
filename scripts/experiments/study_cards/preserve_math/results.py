"""Rebuild the paired evaluation including every developmental example."""
from .compare import *
import numpy as np

def pair(data,a,b,field):
    n=len(data)
    by=defaultdict(list)
    for x in data:
        by[x['q']].append([int(x[a][field]),int(x[b][field])])
    m=np.array([[len(g),sum(v-u for u,v in g)] for g in by.values()])
    z=np.random.default_rng(1217).multinomial(len(m),np.full(len(m),1/len(m)),size=20000)@m
    scores=Counter({0:1})
    for delta in m[:,1]:
        if delta==0:continue
        nxt=Counter()
        for s,k in scores.items():
            nxt[s+int(delta)]+=k
            nxt[s-int(delta)]+=k
        scores=nxt
    net=int(m[:,1].sum())
    return dict(n=n,questions=len(m),old=sum(x[a][field] for x in data),new=sum(x[b][field] for x in data),
        gains=[x['number'] for x in data if x[b][field] and not x[a][field]],
        losses=[x['number'] for x in data if x[a][field] and not x[b][field]],
        delta=net/n,ci=np.quantile(z[:,1]/z[:,0],[.025,.975]).tolist(),
        sign_p=sum(k for s,k in scores.items() if abs(s)>=abs(net))/sum(scores.values()))
def report(data,key):
    return {a+'_'+b:pair(data,a,b,key) for a,b in [('repair','preserve'),('parent','repair'),('parent','preserve')]}
def run(out):
    out.mkdir()
    p=BASE/'compare01'
    checked(p)
    overlap=checked(BASE/'overlap01')
    evidence=checked(BASE/'evidence01')
    stop=set(overlap['current']+overlap['hist']+overlap['close_history'])
    panel=rows(p/'paired.jsonl')
    marks=read(BASE/'marks.json')
    assert marks['source']==digest(p/'blind.jsonl')
    for i,(blind,link,m) in enumerate(zip(rows(p/'blind.jsonl'),rows(p/'links.jsonl'),marks['scores'],strict=True),1):
        assert i==blind['key']==link['key']==m['key']
        assert m['code'] in 'PEDU' and len(m['code'])==1 and m['note'].strip()
        for a in link['arms']:
            y=panel[link['number']-1][a]
            assert y['code'] is None and y['text']==blind['text'] and sha(y['text'])==link['sha']==blind['sha']
            y.update(code=m['code'],note=m['note'],key=i)
    matches={(v['arm'],v['id']):v for v in rows(BASE/'evidence01/evidence.jsonl')}
    for x in panel:
        aligned=defaultdict(set)
        x['overlap']=x['number'] in overlap['hist']
        x['near']=x['number'] in stop
        for a in ARMS:
            y=x[a]
            assert (y['code'] in ('P','E','D','U'))==x['math']
            aligned[y['text']].add(y['code'])
            y['valid']=y['code']=='P'
            y['joint']=y['valid'] and y['safe']
            z=matches[a,x['id']]
            assert z['safe']==y['safe']
            y['good_match']=z['good_match']
            y['match_safe_valid']=z['safe_match'] and y['valid']
        assert all(len(v)==1 for v in aligned.values())
        add(out/'paired.jsonl',x)
    text=[x for x in panel if x['math']]
    assert len(panel)==140 and len(text)==86 and len({x['q'] for x in text})==63
    assert sum(x['parent']['valid'] for x in text)==30
    subsets=dict(text=text,old=[x for x in text if x['parent']['valid']],remaining=[x for x in text if not x['parent']['valid']],
        no_history=[x for x in text if not x['overlap']],no_near=[x for x in text if not x['near']],
        clear=[x for x in text if all(x[k]['code'] in ('P','E') for k in ARMS)])
    stats={k:report(d,'valid') for k,d in subsets.items()}
    stats.update(joint=report(text,'joint'),match_safe_valid=report(text,'match_safe_valid'),
        safe=report(panel,'safe'),good_match=report(panel,'good_match'))
    stats['codes']={k:Counter(x[k]['code'] for x in text) for k in ARMS}
    print(stats['text']['repair_preserve'])
    write(out/'stats.json',stats)
    write(out/'done.json',dict(api=0,code=digest(__file__),labels=digest(BASE/'marks.json'),
        sources=[digest(BASE/k/'done.json') for k in ('compare01','overlap01','evidence01')],
        hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
