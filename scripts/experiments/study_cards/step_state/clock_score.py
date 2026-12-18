"""Diagnosis-only local comparisons, complete four-class denominators."""
import numpy as np
from .io import write,read,rows,lines,sha,use
from . import SEED
LABELS=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
VS=[('O','E'),('O','S'),('Clock','E'),('Visit','Clock'),('Batch','Visit'),('O','Batch'),('Reverse','O'),
    ('SM','SQ'),('SM','S'),('OM','O'),('OM','OQ'),
    ('fixed_O','fixed_E'),('fixed_Clock','fixed_E'),('fixed_Visit','fixed_Clock'),
    ('fixed_Batch','fixed_Visit'),('fixed_O','fixed_Batch'),('fixed_Reverse','fixed_O'),('fixed_O','fixed_Visit')]

def macro(a):
    d=np.diagonal(a,axis1=-2,axis2=-1)
    return np.mean(2*d/np.maximum(a.sum(-1)+a.sum(-2)[...,:4],1),axis=-1)

def table(cases,names,vs):
    keys,j=np.unique([r['q'] for r in cases],return_inverse=True)
    weights=np.random.default_rng(SEED).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=10000)
    scores={};draws={};paired={}
    for name in names:
        tab=np.zeros((len(keys),4,5),int)
        for r,h in zip(cases,j):
            label=r['pred'][name]
            tab[h,LABELS.index(r['gold']),LABELS.index(label) if label in LABELS else 4]+=1
        a=tab.sum(0); support=a.sum(1);tp=np.diag(a)
        assert a.sum()==len(cases)
        scores[name]=dict(n=len(cases),support=support.tolist(),matrix=a.tolist(),correct=int(tp.sum()),macro=float(macro(a)),
                     recalls=[int(x)/int(n) if n else None for x,n in zip(tp,support,strict=True)])
        draws[name]=macro((weights@tab.reshape(len(keys),20)).reshape(-1,4,5))
    for l,r in vs:
        changes=[e for e in cases if e['pred'][l]!=e['pred'][r]]
        def correct(key):return [e['index']+1 for e in changes if e['pred'][key]==e['gold']]
        paired[l+'-'+r]=dict(delta=scores[l]['macro']-scores[r]['macro'],
                        ci=np.quantile(draws[l]-draws[r],[.025,.975]).tolist(),
                        win=correct(l),loss=correct(r),changes=len(changes))
    subsets={}
    for k,flag in [('ties',lambda x:x['ties']>0),('untied',lambda x:not x['ties']),
        ('refilled',lambda x:x['refilled']),('coded',lambda x:x['coded']),('support',lambda x:x['support']>0)]:
        z=[e for e in cases if flag(e)]
        subsets[k]=dict(n=len(z),correct={name:sum(x['pred'][name]==x['gold'] for x in z) for name in names})
    return dict(scores=scores,pairs=paired,subsets=subsets,n=len(cases),items=len(keys),labels=LABELS+['unparsed'])

def run(out,folder):
    from ..math_state.common import checked
    preds=rows(use(folder,'predictions.jsonl'))
    refs=rows(checked('boundary01','paired.jsonl'))
    assert len(preds)==len(refs)==700
    for a,b in zip(preds,refs,strict=True):
        assert a['id']==b['id'] and a['index']==b['index']
        a['gold']=b['gold']
    lines(out/'samples.jsonl',preds)
    for key,x in [('oof',preds[:420]),('stage',preds[420:560]),('dev',preds[560:])]:
        res=table(x,list(x[0]['pred']),VS)
        print(key,[(k,v['correct'],round(v['macro'],4)) for k,v in res['scores'].items()])
        write(out/(key+'.json'),res)
    write(out/'checks.json',dict(predictions=sha(use(folder,'predictions.jsonl')),references=sha(checked('boundary01','paired.jsonl')),
           method='diagnosis only, offline',seed=SEED,B=10000,api=0))
