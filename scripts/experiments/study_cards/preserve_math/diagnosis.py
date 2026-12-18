"""Selective P/T readout with frozen, independently archived linear classifiers."""
from .panel import *
from ..harness.harness import design,readout,packet
from ..transfer_gate.context import encode,P,T
import numpy as np,joblib
from scipy.sparse import hstack
from scipy.special import logit
from math import log
from threadpoolctl import threadpool_limits

def gate(old,full,margin,second):
    if old!=full or old not in (P,T) or abs(margin)>=log(2) or abs(second)<log(2):
        return old
    return T if second>0 else P

def run(out):
    out.mkdir()
    root=BASE.parent
    b=root/'harness_paired_20261216_r1'
    c=root/'transfer_gate_20261216_r1/fit03'
    src=root/'gold_evidence_first/inputs_v1'
    paths=[b/'model420.joblib',c/'models.joblib',root/'harness_public_20261216_r1/public.jsonl',
        root/'harness_release_20261216_r2/public.jsonl',src/'stage2.jsonl',src/'dev_prompts.jsonl',c/'blind.jsonl']
    assert digest(paths[0])==read(root/'harness_verify_20261216_r1/config.json')['artifacts'][paths[0].name]
    for n,h in read(c/'freeze.json').items():assert digest(c/n)==h
    assert read(b/'selection420.json')['best']=='base0'
    selection=read(c/'selection.json')
    assert selection['best']=='both_sqrt' and selection['chosen']['both_sqrt']['threshold']==.65
    net=joblib.load(paths[0])
    scale,secondary=joblib.load(paths[1])['both_sqrt']
    old=rows(paths[3])
    records=rows(paths[2])
    raw=[dict(sample_id=x['sample_id'],messages=x['messages'][:2]) for f in paths[4:6] for x in rows(f)]
    assert len(raw)==280 and len(records)==700
    assert len({r['id'].split('||')[0] for r in records})==700
    assert not {r['qid'] for r in records[:420]}&{r['qid'] for r in records[420:]}
    assert [r['id'] for r in records]==read(c/'config.json')['ids']
    x=[design(r,v) for r,v in zip(records[420:],raw,strict=True)]
    text,h,core,t,e=[np.array(v) for v in zip(*x)]
    tf,sc=net['transform']
    z=hstack([tf.transform(text),sc[0].transform(h),sc[1].transform(core)*.3],format='csr')
    clf=net['models']['base0']
    full=readout(net['tree'],core,clf.predict(z))
    cl=list(clf.classes_)
    l=clf.decision_function(z)
    gap=l[:,cl.index(T)]-l[:,cl.index(P)]
    v=np.stack([np.concatenate(encode(r)) for r in raw])
    p=secondary.predict_proba(scale.transform(v).clip(-4,4))[:,1]
    for i,(r,a,f,prior) in enumerate(zip(records[420:],old,raw,rows(c/'blind.jsonl'),strict=True)):
        assert r['id']==a['id']==f['sample_id']==prior['id']
        assert full[i]==a['prefix_candidate'] and a['prediction']==prior['old']
        assert abs(p[i]-prior['probs']['both_sqrt'])<1e-10
        d=float(logit(p[i])-logit(.65))
        y=gate(a['prediction'],full[i],float(gap[i]),d)
        add(out/'blind.jsonl',dict(id=r['id'],qid=r['qid'],margin=float(gap[i]),relative=d,
            prefix=full[i],old=a['prediction'],all_second=prior['selected'],proposed=y))
    write(out/'done.json',dict(api=0,fit=0,source={str(f):digest(f) for f in paths},plan=digest(BASE/'诊断预案.md'),
          entry=digest(__file__),hashes={'blind.jsonl':digest(out/'blind.jsonl')}))
    print('frozen',len(raw))
if __name__=='__main__':
    with threadpool_limits(1):run(BASE/sys.argv[1])
