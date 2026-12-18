"""Check reversed token pairs and keep the non-overlap sensitivity separate."""
from .compare import *
import numpy as np
def paired(s,field='safe'):
    by=defaultdict(list)
    for x in s:by[x['q']].append(x)
    totals=np.array([[len(xs)]+[sum(x[a][field] for x in xs) for a in ARMS] for xs in by.values()])
    rng=np.random.default_rng(1217)
    weights=rng.multinomial(len(by),np.full(len(by),1/len(by)),size=20000)
    b=weights@totals
    report=dict(n=len(s),questions=len(by),levels=totals.sum(0)[1:].tolist())
    for j,i in [(2,1),(3,1),(3,2)]:
        diff=(b[:,j]-b[:,i])/b[:,0]
        report[ARMS[j-1]+'-'+ARMS[i-1]]=dict(delta=float((totals[:,j]-totals[:,i]).sum()/len(s)),
            limits=np.quantile(diff,[.025,.975]).tolist())
    return report

def balance(s,out,name):
    by=defaultdict(list)
    for x in s:by[x['tokens'][x['pivot']],x['bad']].append(x)
    result=dict(n=len(s),q=len({x['q'] for x in s}))
    pairs=[]
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    for (a,b),forward in list(by.items()):
        if a>=b or (b,a) not in by:continue
        reverse=by[b,a]
        info=dict(tokens=[a,b],words=[t.decode([a]),t.decode([b])],
                  ids=[[x['id'] for x in grp] for grp in (forward,reverse)])
        for arm in ARMS:
            v=[meanq([x['q'] for x in grp],[x[arm]['margin'] for x in grp]) for grp in (forward,reverse)]
            info[arm]=dict(forward=v[0],reverse=v[1],both=st.mean(v))
        pairs.append(info)
        add(out/(name+'.jsonl'),info)
    result['pairs']=len(pairs)
    result['matched']=sum(len(z) for x in pairs for z in x['ids'])
    for arm in ARMS:
        keys=[x['q'] for x in s]
        result[arm]=dict(margin=meanq(keys,[x[arm]['margin'] for x in s]),
                         win=meanq(keys,[x[arm]['margin']>0 for x in s]),
                         balanced=st.mean(x[arm]['both'] for x in pairs) if pairs else None)
    return result

def run(out,compare):
    out.mkdir()
    src=BASE/compare
    for f,v in read(src/'done.json')['hashes'].items():assert sha(src/f)==v
    p=BASE/'panel01'
    overlaps=BASE/'overlap01'
    assert read(overlaps/'verified.json')['sha']==sha(overlaps/'overlap.jsonl')
    seen={x['id'] for x in rows(overlaps/'overlap.jsonl') if x['current'] or x['text']}
    assert len(seen)==5
    dev=rows(src/'paired.jsonl')
    data=rows(p/'probe.jsonl')
    train=rows(p/'train.jsonl')
    hist=Counter((x['tokens'][x['pivot']],x['bad']) for x in train)
    for x,y in zip(data,[x for x in rows(src/'margins.jsonl') if not x['train']],strict=True):
        assert x['id']==y['id']
        x.update(y)
        a,b=x['tokens'][x['pivot']],x['bad']
        add(out/'pressure.jsonl',dict(id=x['id'],q=x['q'],same=hist[a,b],reverse=hist[b,a],
            changes={k:x[k]['margin']-x['uniform']['margin'] for k in ARMS[1:]}))
    results={}
    for name,exclude in [('all',set()),('unseen',seen)]:
        results[name]=dict(safe=paired([x for x in dev if x['id'] not in exclude]),
                           forced=balance([x for x in data if x['id'] not in exclude],out,name))
    print(results)
    save(out/'stats.json',results)
    save(out/'done.json',dict(source=sha(src/'done.json'),rule=sha(BASE/'方向核验.md'),code=sha(__file__),
        api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
