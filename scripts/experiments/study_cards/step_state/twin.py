"""Can a deployed reader change its citation under two allocations that a fixed predictor cannot distinguish?"""
from collections import Counter,defaultdict
import numpy as np
from .read_tree import order
from .assess import compact,paired,overall
from .tree_inputs import sorted_tuple
from .io import read,rows,sha,write,lines,use
from . import ROOT,SEED

def summarize(z):
    names=compact(z)
    counts={a:{m:sum(e['scores'][a][m] for e in z) for m in v} for a,v in z[0]['scores'].items()}
    groups=defaultdict(list)
    for e in z:groups[sorted_tuple(e)].append(e)
    scores={}
    for k,h in names.items():
        scores[k]={m:dict(raw=[counts[v][m] for v in h],
            mean=float(np.mean([counts[v][m] for v in h])),
            balanced=float(np.mean([np.mean([[p['scores'][a][m] for a in h] for p in g]) for g in groups.values()])))
                 for m in counts[h[0]]}
    return dict(n=len(z),groups=len(groups),people=len(set(e['u'] for e in z)),metrics=scores)

def independent(lookup,base,rich):
    # Partial identification after a relation has been predicted. '?' is an explicit abstention.
    seq=lookup[base['q']]
    stats={}
    for method,c in seq.items():
        active=[lookup[q][method]==c for q in base['qs'][1:]]
        possible=['0' if not flag else ('1' if b['k']==b['n'] else '2' if b['k']==0 else '?') for b,flag in zip(base['blocks'],active)]
        full=['0' if not flag else ('1' if v else '2') for v,flag in zip(base['correct'],active)]
        for tag,visible in [('total',possible),('retrieved',full)]:
            name=method+'.'+tag
            z=c+''.join(visible)
            answer=base['code']
            reads=sum(t=='?' for t in possible) if tag=='retrieved' else 0
            assert not any(v=='1' and not ok or v=='2' and ok for v,ok in zip(visible,base['correct']))
            if tag=='retrieved':assert rich['out'][method]==[z,z]
            stats[name]=dict(right=int(z==answer),available=int('?' not in z),unknown=int('?' in z),reads=reads,
               skipped=sum(v=='?' for v in visible),success=sum(v==w=='1' for v,w in zip(visible,answer[1:])),
               missed=sum(v in ('0','?') and w!='0' for v,w in zip(visible,answer[1:])),
               error=sum(v in ('1','2') and w=='0' for v,w in zip(visible,answer[1:])),
               failure=sum(v==w=='2' for v,w in zip(visible,answer[1:])),actual=z)
    return stats

def run(out,envpair,flips,ordinary,bits,single):
    raw={e['i']:e for e in rows(use(ordinary,'samples.jsonl'))}
    compat={e['i']:e for e in rows(use(bits,'samples.jsonl')) if e['u']>420}
    assert set(compat)==set(raw) and len(raw)==208
    lookup=read(use(single,'mapping.json'))
    q=rows(use(flips,'samples.jsonl'))
    flip={(sorted_tuple(x),tuple(x['correct'])):x for x in q}
    assert len(flip)==600
    audit=[];names=defaultdict(Counter)
    for x in raw.values():
        result=independent(lookup,compat[x['i']],x)
        audit.append(dict(i=x['i'],part=x['part'],methods=result))
        for k,z in result.items():names[k].update({u:n for u,n in z.items() if u!='actual'})
    lines(out/'citation.jsonl',audit)
    assert names['oracle.total']['unknown']==40 and names['oracle.retrieved']['right']==208
    write(out/'lookup.json',dict(n=208,links=255,methods=names))
    trials=[]
    for z in rows(use(envpair,'samples.jsonl')):
        if not z.get('math',{}).get('witness'):continue
        a=raw[z['i']];rev=(int(a['qs'][1])>int(a['qs'][2]))
        alt=z['math'];assert a['code']==alt['action'] and abs(z['actual']-alt['switched_p'])<1.e-10
        def fetch(v):return flip[sorted_tuple(a),tuple(v[::-1] if rev else v)]
        x=fetch(a['correct']);y=fetch(alt['switched'])
        assert x['code']==order(a['code'],rev) and y['code']==order(alt['possible'],rev)
        c=[p for p in (1,2) if x['code'][p]!=y['code'][p]];assert c
        assert len(c)<=2
        results={}
        for m in x['out']:
            old=x['out'][m];new=y['out'][m]
            same=all(l==r for l,r in zip(old,new))
            correct=all(t==x['code'] for t in old) and all(t==y['code'] for t in new)
            links=all(t[1:]==x['code'][1:] for t in old) and all(t[1:]==y['code'][1:] for t in new)
            positions=all(all(v[j]==x['code'][j] for v in old) and all(v[j]==y['code'][j] for v in new) for j in c)
            assert not (same and correct) and (not correct or links and positions)
            results[m]=dict(match=int(correct),same=int(same),links=int(links),target=int(positions),
                   one_half=int(all(t==x['code'] for t in old)),other_half=int(all(t==y['code'] for t in new)))
        assert results['oracle']['match']==1
        trials.append(dict(i=z['i'],u=z['u'],part=z['part'],q=z['q'],qs=a['qs'],views=[x['i'],y['i']],
                  codes=[x['code'],y['code']],scores=results,forecast=z['actual'],switched=alt['switched_p']))
    assert len(trials)==21
    lines(out/'samples.jsonl',trials)
    report=summarize(trials)
    write(out/'metrics.json',report)
    write(out/'checks.json',dict(n=21,api=0,plan=sha(ROOT/'同一预测输入下的部署检验.md'),sources=[envpair,flips,ordinary,bits,single]))
    print(report['n'],report['people'],report['groups'],{k:v['match']['mean'] for k,v in report['metrics'].items()})
