"""Equal-student scoring for all first attempts and new-cluster transfer, without changing labels."""
from common import *
from structfit import PROBES,CHANNEL,MAIN
from panel import Panel
from estimates import describe,paired,holm
from score import arrays,load,rates
from concurrent.futures import ProcessPoolExecutor
def worker(arg):
    out,src,edges,prior,sp,draws=arg
    p=Panel()
    d,ref,_=load(p,prior,'A',sp)
    fs=range(5) if sp=='train' else [5]
    def matrix(ending):
        raw=defaultdict(list)
        for f in fs:
            with np.load(src/f'{f}_{ending}.npz') as z:
                for k in z.files:raw[k].append(z[k])
        samp=np.concatenate(raw.pop('i'))
        idx=np.argsort(samp);idx=idx[np.isin(samp[idx],d['i'])]
        assert np.array_equal(samp[idx],d['i'])
        return {k:np.concatenate(v)[idx] for k,v in raw.items()}
    pr=matrix('pred');flags=matrix('flags')
    i=d['i'];u=d['u'];y=pr.pop('y');h=pr.pop('peer')
    assert np.array_equal(y,d['y']) and np.array_equal(h,d['peer'])
    pr.update({k:ref[k] for k in ('opportunity','total','legacy','path','goal')})
    with np.load(edges/'static.npz') as z:
        new=z['new'][i];coded=z['coded'][i];counts=z['counts'][i,:,1];cl=z['cluster'][i]
    np.savez_compressed(out/f'{sp}_samples.npz',i=i,u=u,y=y,cluster=cl,new=new,coded=coded,batches=counts,**pr)
    sets={'all':np.ones(len(i),bool),'coded':coded,'new_coded':new&coded}
    for j,k in enumerate(CHANNEL):
        sets[k]=new&(counts[:,j]>0)
    report={}
    for name,good in sets.items():
        if not np.any(good):report[name]={'n':0};continue
        z={k:v[good] for k,v in pr.items()}
        f={k:v[good] for k,v in flags.items()}
        a=describe(y[good],z,u[good],p.t[i[good]],h[good],cl[good])
        a['rates']=rates(f,u[good])
        primary=[(k,'exposure') for k in list(PROBES)]
        comp=[('static','route'),('exposure','static'),('route','total'),('joint','total'),('joint','legacy'),('joint','path'),
             ('same_role','operation'),('same_condition_role','same_condition'),*primary]
        comp+=[(k,k+'_'+t) for k in ('operation','same_role','same_condition_role','transfer','strict_transfer','joint') for t in ('other','rotate')]
        ci=paired(u[good],cl[good],y[good],z,comp,draws)
        if name=='all':
            for metric in ['loss','auc']:
                if ci[metric]:holm(ci[metric],[k+'-exposure' for k in MAIN])
        for k,b in comp:
            assert abs(ci['loss'][k+'-'+b]['point']-a['loss'][k]+a['loss'][b])<1.e-11
        if name in ['transfer','strict_transfer','all']:
            a['cluster_original_sensitivity']=paired(u[good],p.cluster[i[good]],y[good],z,primary,draws,False)
        a['ci']=ci
        save(out/f'{sp}_{name}.json',a)
        report[name]=dict(n=a['n'],people=a['people'],clusters=a['clusters'],errors=a['errors'],mixed=a['within']['people'],
            local={k:ci['loss'][k+'-exposure'] for k in list(PROBES)},baseline={k:a['loss'][k] for k in ['route','static','exposure','legacy','total']})
        print(sp,name,a['n'],flush=True)
    return sp,report
from collections import defaultdict
def run(out,fit='structure_fit01',train='ms_train01',ext='ms_ext01',draws='5000'):
    src=source(fit);info=read(src/'settings.json')
    assert not read(src/'verified.json')['smoke']
    tr=source(train);pub=source(ext);e=source(info['edge'])
    assert read(tr/'settings.json')==read(pub/'settings.json') and read(tr/'settings.json')['feature']==info['feat']
    checkfile(HERE/'estimates.py',read(source('score_check01')/'config.json')['code']['estimates.py'])
    sign(out,[q/'status.json' for q in [src,tr,pub,e,source('score_check01')]])
    save(out/'settings.json',dict(draws=int(draws),probes=PROBES,main=MAIN,cluster='catalogue02'))
    with ProcessPoolExecutor(2) as pool:
        summaries=dict(pool.map(worker,[(out,src,e,tr if sp=='train' else pub,sp,int(draws)) for sp in ('stage','dev','train')]))
    save(out/'summary.json',summaries)
    print({k:[v[t]['n'] for t in ('all','coded','transfer','strict_transfer')] for k,v in summaries.items()})
