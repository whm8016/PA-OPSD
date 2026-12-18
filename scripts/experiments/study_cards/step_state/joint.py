"""Within exactly the same forecast: do two histories need different references with identical L features?"""
from collections import Counter,defaultdict
from itertools import groupby
import numpy as np
from .io import rows,sha,write,use,lines,read
from .envelope import mapping,rebuilt
from .stream import full_data,relation,grams,idx,T,L,COL
from .panel import body,h
from . import ROOT,DIR

def swap(q,ids,mask,rel,ev,y,history):
    prior,by=history
    for i,w in zip(ids,mask,strict=True):
        if not w:continue
        t=ev[i]['t']
        for j in by[t]:
            if y[j]==y[i]:continue
            key=rel(q,ev[i]['q'])[0]
            if key==rel(q,ev[j]['q'])[0]:
                return [i,j],list(key)
    return [],[]

def summarize(data,kind):
    sel=[x for x in data if kind in x]
    groups=[x[kind] for x in sel]
    changed=[x for x in sel if x[kind]['witness']]
    bad=[x for x in sel if x[kind]['uncertain']]
    return dict(n=len(sel),people=len(set(x['u'] for x in sel)),n_with_ref=sum(bool(g['refs']) for g in groups),
      cited=sum(any(g['active']) for g in groups),links=sum(sum(g['active']) for g in groups),
      uncertain=len(bad),at_risk_users=len(set(x['u'] for x in bad)),
      same_threshold=sum(x['stable'] for x in bad),identical=len(changed),people_identical=len(set(x['u'] for x in changed)),
      all_threshold_identical=sum(x['stable'] for x in changed),
      identical_in_mistakes=sum(x['y']==0 for x in changed),
      verified_err=max((x[kind]['error'] for x in changed),default=None),
      percentiles=np.percentile([x['width'] for x in bad],[25,50,75]).tolist() if bad else None)

def check_refs(refs,mask,past,by,ev,y,rel,q,F,k,fit,curve,blocks,origin=None):
    choices=[]
    for i in refs:
        same=by[ev[i]['t']]
        assert i in same and ev[i]['t']<ev[k]['t'] and ev[i]['u']==ev[k]['u']
        choices.append(any(y[j]!=y[i] for j in same))
    uncertain=any(a and b for a,b in zip(choices,mask,strict=True))
    sw,key=swap(q,refs,mask,rel,ev,y,(past,by))
    assert not sw or uncertain
    result=dict(refs=refs,active=mask,uncertain=uncertain,witness=sw,signature=key,values=[y[i] for i in refs])
    if origin is not None:
        assert uncertain==origin['ambiguous'] and result['values']==origin['correct']
    if sw:
        groups,flags=mapping(q,past,blocks,rel)
        original=[y[i] for i,_,_ in past]
        after=[y[i]^int(i in sw) for i,_,_ in past]
        assert all(sum(original[l:r])==sum(after[l:r])==n for l,r,n in blocks)
        z=rebuilt(after,groups,past)
        err=float(np.max(abs(F[k,idx(T+L)]-z)))
        assert err<1.e-10
        # All remaining model inputs are batch functions or public fixed fields.
        z0=rebuilt(original,groups,past)
        assert np.max(abs(np.array(z)-z0))<1.e-10
        logit=curve['constant']+np.dot(fit,z)
        p=float(1./(1.+np.exp(-logit)))
        assert abs(curve['actual']-p)<1e-10
        altered=[y[i]^int(i in sw) for i in refs]
        assert altered!=result['values']
        result.update(switched=altered,error=err,switched_p=p)
        if origin is not None:
            code=origin['code']
            now=code[0]+''.join('0' if not c else '1' if a else '2' for c,a in zip(mask,altered))
            assert now!=code and now in origin['compatible']
            result.update(action=code,possible=now)
    return result

def run(out,mode,env,proof,pilot=None):
    spec=read(use(env,'verified.json'))
    assert spec['stream']=='external01'
    settings=dict(forecasts=sha(use(env,'predictions.jsonl')),proof=sha(use(proof,'samples.jsonl')),
                  plan=sha(ROOT/'同一次预测与引用约定.md'),source=sha(DIR/'joint.py'),api=0)
    write(out/'settings.json',settings)
    curves={e['i']:e for e in rows(use(env,'predictions.jsonl'))}
    if mode=='smoke':curves={i:v for i,v in curves.items() if v['u'] in (435,526,606,614,677)}
    else:assert mode=='full' and settings==read(use(pilot,'settings.json')) and len(curves)==29184
    fits={v['fold']:v['coef'] for v in rows(use(env,'fits5.jsonl'))}
    a={x['i']:x for x in rows(use(proof,'samples.jsonl')) if x['u']>420}
    assert len(a)==208
    ev,y,people,it,qm=full_data(True)
    F=np.load(use(spec['stream'],'fold5.npz'))['features']
    pr=COL.index('rasch');rel=relation(it,qm)
    gram={q:grams(body(r['body'])) for q,r in it.items()}
    tags={q:set(r['tags']) for q,r in it.items()}
    records=[]
    for u,seq in groupby(ev,lambda e:e['u']):
        if u<=420:continue
        prior=[];used=Counter();by=defaultdict(list);blocks=[]
        for t,elements in groupby(seq,lambda e:e['t']):
            obs=list(elements)
            batch=sorted([v for v in obs if v['first']],key=lambda v:int(v['q']))
            for e in batch:
                i=e['i'];q=e['q']
                if i not in curves:continue
                x=curves[i]
                assert x['u']==u and x['q']==q and x['t']==t
                lo,hi=x['lo'],x['hi']
                sample=dict(u=u,i=i,q=q,y=y[i],part='stage' if u<=560 else 'dev',actual=x['actual'],
                      stable=not any(lo<c<=hi for c in (.5,.7,.8)),lo=lo,hi=hi,width=hi-lo)
                args=(prior,by,ev,y,rel,q,F,i,fits[x['fold']],x,blocks)
                def rank(id0):
                    q0=ev[id0]['q']
                    aa,bb=gram[q],gram[q0]
                    return ev[id0]['t'],len(aa&bb)/max(1,len(aa|bb)),h(q0)
                candidates=sorted([ix for ix,w,_ in prior if used[w]==1 and w!=q and it[w]['cluster']!=it[q]['cluster'] and tags[q]&tags[w]],key=rank,reverse=True)
                leaf=[j for j in candidates if it[ev[j]['q']]['tags'][-1]==it[q]['tags'][-1]]
                for label,arr in [('leaf',leaf[:2]),('overlap',candidates[:2])]:
                    sample[label]=check_refs(arr,[True]*len(arr),*args)
                if i in a:
                    r=a[i]
                    assert not y[i] and all(e[k]==r[k] for k in ('u','q','t','i'))
                    sample['math']=check_refs(r['old'],[z!='0' for z in r['code'][1:]],*args,origin=r)
                records.append(sample)
            if not batch:continue
            start=len(prior)
            prior.extend((e['i'],e['q'],float(F[e['i'],pr])) for e in batch)
            by[t]=[e['i'] for e in batch]
            blocks.append((start,len(prior),sum(y[i] for i in by[t])))
            used.update(e['q'] for e in obs)
    lines(out/'samples.jsonl',records)
    report={label:{k:summarize(rs,k) for k in ('leaf','overlap','math')} for label,rs in [
            ('all',records),('stage',[x for x in records if x['u']<=560]),('dev',[x for x in records if x['u']>560]),
            ('mistake',[x for x in records if not x['y']])]}
    assert len(records)==len(curves)
    rest=[dict(i=i,reason='current' if a[i]['current'] else a[i]['t'][:7]) for i in a if i not in curves]
    lines(out/'omitted.jsonl',rest)
    write(out/'verified.json',dict(result=report,omitted=Counter(x['reason'] for x in rest),api=0))
    print(report['all'])
