"""Equal-person evaluation on the same locked A observations."""
from common import *
from withinfit import CHANNELS,ARMS
from features import X
from estimates import describe,paired,holm
from score import load,rates
from panel import Panel
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from components import compute
primary=[('text','total')]+[(k,k+'_opp') for k in CHANNELS]
comp=primary+[('item','opportunity'),('text','legacy'),('semantic','total')]+[(k,k+'_'+m) for k in CHANNELS for m in ('other','rotate')]
def worker(args):
    out,src,sp,B=args
    p=Panel();training=sp=='train'
    base=source('ms_train01' if training else 'ms_ext01')
    d,old,_=load(p,base,'A',sp)
    i,u,y,h,c,t=[d[k] for k in ('i','u','y','peer','cluster','t')]
    acc=defaultdict(list)
    for f in (range(5) if training else [5]):
        with np.load(src/f'{f}_pred.npz') as pr,np.load(src/f'{f}_evidence.npz') as z,np.load(source('ms_full01')/f'fold{f}.npz') as feat:
            assert np.array_equal(pr['i'],z['i'])
            for k in pr.files:acc[k].append(pr[k])
            for k in z.files:
                if k!='i':acc['check_'+k].append(z[k])
            ix=pr['i'];cnt=np.expm1(feat['base'][ix,X.index('q_n')])
            assert np.allclose(cnt,cnt.round())
            acc['check_peers'].append(cnt.round().astype(int))
        for line in rows(src/f'{f}_checks.jsonl'):
            m=np.datetime64(line['month'],'M').astype(int)
            fit,test=p.masks(f)
            assert np.array_equal(p.i[fit&p.observed&(p.month<m)],line['train'])
            assert np.array_equal(p.i[test&p.A&(p.month==m)],line['test'])
    si=np.concatenate(acc.pop('i'));idx=np.argsort(si)
    idx=idx[np.isin(si[idx],i)]
    assert np.array_equal(si[idx],i)
    probs={k:np.concatenate(z)[idx] for k,z in acc.items()}
    assert np.array_equal(probs.pop('y'),y) and np.array_equal(probs.pop('peer'),h)
    diff={k:max(abs(probs[k]-old[k])) for k in ('total','opportunity')}
    assert max(diff.values())<2.e-5,diff
    probs['legacy']=old['legacy']
    masks={k[5:]:probs.pop(k) for k in list(probs) if k.startswith('flag_')}
    cov={k[6:]:probs.pop(k) for k in list(probs) if k.startswith('check_')}
    np.savez_compressed(out/f'{sp}_samples.npz',**d,**probs,**{f'ev_{k}':v for k,v in cov.items()})
    summary={}
    groups={'all':np.ones(len(i),bool),'no_peer':cov['peers']==0,'peer1_9':(cov['peers']>0)&(cov['peers']<10),'peer10':cov['peers']>=10}
    for k in CHANNELS:groups[k]=cov[k+'_ct']>0
    coverage={}
    for k in CHANNELS:
        for key in ('ct','mixed','differs'):
            mask=cov[k+'_'+key]>0
            coverage[k+'_'+key]=dict(n=mask.sum(),people=len(set(u[mask])),clusters=len(set(c[mask])))
    for group,take in groups.items():
        if not take.any():continue
        use=comp if group=='all' else ([(group,group+'_'+t) for t in ('opp','other','rotate')] if group in CHANNELS else [('text','total'),('item','opportunity')])
        logits={k:probs[k][take] for k in sorted({k for pair in use for k in pair})}
        result=describe(y[take],logits,u[take],t[take],h[take],c[take])
        result['rates']=rates({k:v[take] for k,v in masks.items()},u[take])
        z=paired(u[take],c[take],y[take],logits,use,B)
        if group=='all':
            result['coverage']=coverage
            for metric in ('loss','auc'):holm(z[metric],[k+'-'+b for k,b in primary])
        for a,b in use:assert abs(result['loss'][a]-result['loss'][b]-z['loss'][a+'-'+b]['point'])<1.e-10
        result['ci']=z
        save(out/f'{sp}_{group}.json',result)
        summary[group]=dict(n=len(u[take]),people=result['people'],contrast=z['loss'][use[0][0]+'-'+use[0][1]])
    part=compute(u,t,c,y,{k:probs[k] for k in sorted({a for pair in primary for a in pair})},primary,False,B)
    save(out/f'{sp}_parts.json',part)
    print(sp,summary['all'],flush=True)
    return sp,dict(agreement=diff,table=summary,coverage=coverage)
def run(out,src='contrast_fit01',draws='5000'):
    fit=source(src)
    assert not read(fit/'verified.json')['smoke']
    checkfile(HERE/'components.py',read(source('part_check01')/'config.json')['code']['components.py'])
    checkfile(HERE/'estimates.py',read(source('score_check01')/'config.json')['code']['estimates.py'])
    sign(out,[source(k)/'status.json' for k in [src,'ms_train01','ms_ext01','ms_score01','ms_full01','score_check01','part_check01']])
    save(out/'settings.json',dict(primary=primary,all=comp,draws=int(draws)))
    with ProcessPoolExecutor(2) as pool:
        info=dict(pool.map(worker,[(out,fit,sp,int(draws)) for sp in ('stage','dev','train')]))
    save(out/'summary.json',info)
