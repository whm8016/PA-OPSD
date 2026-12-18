"""Refit the same historical B estimator for the new, deduplicated outcomes."""
from common import *
from panel import Panel
from model import Data
from fit import cell,FLAGS
from estimates import describe,paired
from score import rates,load
from collections import defaultdict

def run(out,mode='smoke',lock='relink01',smoke=''):
    assert mode in ('smoke','full')
    p=Panel();root=source(lock)
    for name,digest in read(source('fit_smoke01')/'settings.json')['code'].items():checkfile(HERE/name,digest)
    sign(out,[source(k)/'status.json' for k in (lock,'score01','fit_smoke01','features01','swap01')])
    spec=dict(code=sha(HERE/'relfit.py'),lock=lock,scorer=sha(HERE/'estimates.py'),base=sha(source('fit_smoke01')/'settings.json'))
    save(out/'settings.json',spec)
    if mode=='full':
        assert read(source(smoke)/'settings.json')==spec and read(source(smoke)/'verified.json')['smoke']
    all_checks=[];samples=[];summary={};small=mode=='smoke'
    datasets={}
    for rule in ['full','subject']:
        y=np.full(p.N,-1);j=np.full(p.N,-1);intact=np.zeros(p.N,bool)
        for v in rows(root/f'outcomes_{rule}.jsonl'):
            a,b=v['i'],v['j']
            y[a]=v['miss'];j[a]=b;intact[a]=v['intact']
            assert v['reveal']==p.t[b]>p.t[a] and v['miss']==1-p.y[b]
        datasets[rule]=(y,j,intact)
        (out/rule).mkdir()
    for f in ([0] if small else range(6)):
        d=Data(p,source('features01'),source('swap01'),f)
        fit,test=p.masks(f)
        for rule,(y,j,intact) in datasets.items():
            for month in (MONTHS[:1] if small else MONTHS):
                m=np.datetime64(month,'M').astype(int)
                tr=p.i[fit&p.Bpool&(y>=0)&(p.month[j]<m)]
                te=p.i[test&p.Banchor&(y>=0)&(p.month==m)]
                assert len(te)>0 and p.t[j[tr]].max()<p.t[te].min() and not set(p.u[tr])&set(p.u[te])
                a,c,b=cell(out/rule,d,'B',month,tr,te,y,small)
                all_checks.append(dict(f=f,rule=rule,month=month,train=tr,test=te,latest_label=int(p.t[j[tr]].max()),first_anchor=int(p.t[te].min()),models=c))
                for z,i in enumerate(te):
                    samples.append(dict(i=i,j=j[i],u=p.u[i],rule=rule,truth=y[i],intact=intact[i],peer=d.base[i,1],
                                        probs={k:v[z] for k,v in a.items()},flags={k:v[z] for k,v in b.items()}))
        print('finished fold',f,flush=True)
    lines(out/'samples.jsonl',samples);lines(out/'checks.jsonl',all_checks)
    compare=[('total','opportunity'),('path','path_opp'),('path','total'),('only_path','only_tag'),('path','path_other'),('path','path_rotate')]
    if not small:
        for rule,(y,j,intact) in datasets.items():
            for sp in SPLITS:
                s=sorted([v for v in samples if v['rule']==rule and split(v['u'])==sp],key=lambda v:v['i'])
                i=np.array([v['i'] for v in s])
                assert np.array_equal(i,[k for k in p.i[(y>=0)&p.Banchor] if split(p.u[k])==sp])
                assert len(np.unique(j[i]))==len(i)==read(root/'summary.json')[rule][sp]['counted']
                h=np.array([v['peer'] for v in s])
                pr={k:np.array([v['probs'][k] for v in s]) for k in s[0]['probs']}
                masks={k:np.array([v['flags'][k] for v in s],np.uint8) for k in s[0]['flags']}
                original,prior,_=load(p,source('train01' if sp=='train' else 'external01'),'B',sp)
                for name,mask in [('all',np.ones(len(i),bool)),('intact',intact[i]),('different',~intact[i])]:
                    ix=i[mask];u=p.u[ix];c=p.cluster[j[ix]];labs=y[ix]
                    scores={k:v[mask] for k,v in pr.items()}
                    comp=compare.copy()
                    if name=='intact':
                        idx=np.searchsorted(original['i'],ix)
                        assert np.array_equal(original['i'][idx],ix) and np.array_equal(original['y'][idx],labs)
                        for k in ['total','path','path_opp']:
                            scores['old_'+k]=prior[k][idx]
                        comp.extend([('old_path','old_path_opp'),('path','old_path'),('total','old_total')])
                    z=describe(labs,scores,u,p.t[ix],h[mask],c)
                    z['rates']=rates({k:v[mask] for k,v in masks.items()},u)
                    z['paired']=paired(u,c,labs,scores,comp)
                    save(out/f'{rule}_{sp}_{name}.json',z)
                    summary[f'{rule}_{sp}_{name}']=dict(n=len(u),people=z['people'],total=z['loss']['total'],path=z['loss']['path'],
                        gain=z['paired']['loss']['path-path_opp'])
                    if name=='all':print(rule,sp,len(ix),z['loss']['total'],z['loss']['path'],flush=True)
        save(out/'summary.json',summary)
    save(out/'verified.json',dict(smoke=small,models=sum(len(v['models']) for v in all_checks),n=len(samples),
         gradient=max(b['grad_max'] for v in all_checks for b in v['models'].values()),
         change=min(b['weight_change'] for v in all_checks for b in v['models'].values())))
