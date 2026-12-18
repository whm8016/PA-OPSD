"""Recheck the mixture calculation by accumulating each student's six coefficients separately."""
from .source_test import *
from ..dual_read.freeze import NAMES as OLDN
def direct(v,docs,s,mask):
    # Per-pair propensity conditional on left/right character length ordering if requested.
    income=np.zeros((len(v),6));groups=[]
    for i,j in combinations(range(6),2):
        first=(1+np.sign(np.asarray(v)[:,i]-np.asarray(v)[:,j]))/2
        classes=np.sign(np.array([len(x[i])-len(x[j]) for x in docs])) if mask else np.ones(len(v))
        scores=[]
        for k in set(classes):
            idx=np.where(classes==k)[0]
            a=first[idx];w=a-a.mean()
            income[idx,i]+=w
            income[idx,j]-=w
            both=[t for t in idx if s[t][i]!=None and s[t][j]!=None]
            if both:
                x=first[both]
                scores.extend([(u-x.mean())*(s[t][i]-s[t][j]) for t,u in zip(both,x)])
        groups.append(float(np.mean(scores)))
    assert np.max(abs(income.sum(0)))<1e-8
    val=[0.,0.]
    for row,b in zip(s,income,strict=True):
        for g,w in zip(row,b,strict=True):
            if g==None:
                val[0]+=min(w,w*5)
                val[1]+=max(w,w*5)
            else:
                val[0]+=w*g;val[1]+=w*g
    return dict(bounds=[z/len(v)/15 for z in val],by_pair=groups,positive=sum(x>0 for x in groups))
def run(out):
    out.mkdir()
    for f in [BASE/'source01',BASE/'score02',OLD/'freeze01',OLD/'score01']:verify(f)
    metrics={}
    for key in ['old','new']:
        previous=key=='old'
        z=read((OLD if previous else BASE)/'freeze01/choices.jsonl')
        doc=read(PACK/'public.jsonl' if previous else BASE/'pack01/all.jsonl')
        rec=read(OLD/'score01/paired.jsonl' if previous else BASE/'score02/receipt.jsonl')
        picked=[(a,b,r) for a,b,r in zip(z,doc,rec,strict=True) if not a['image' if previous else 'blind']]
        assert all(a['id']==b['id']==r['id'] for a,b,r in picked)
        m=[a['math'][:6] if previous else a['math'][1:] for a,b,r in picked]
        texts=[b['texts'][:6] if previous else b['texts'][1:] for a,b,r in picked]
        s=[[grade(r['scores'][k]) for k in OLDN] if previous else [grade(x) for x in r['scores'][1:]] for a,b,r in picked]
        q=[a['qid'] for a,b,r in picked]
        assert len(set(q))==63 and len(m)==86
        stat=margin(m,np.array(s,float),q) if previous else load(BASE/'source01/results.json')['math']
        raw=direct(m,texts,s,False)
        assert np.allclose(stat['bounds'],raw['bounds'])
        if not previous:assert np.allclose(raw['by_pair'],[a['math'] for a in read(BASE/'source01/pairs.jsonl')])
        metrics[key]=dict(plain=stat,repeat=raw,length=direct(m,texts,s,True))
        print(key,stat['bounds'],stat['ci'],raw['positive'],metrics[key]['length']['bounds'])
    save(out/'results.json',metrics)
    save(out/'done.json',dict(code=sha(Path(__file__)),api=0,source=sha(BASE/'source01/done.json'),hashes={'results.json':sha(out/'results.json')}))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
