"""Evaluate only after terminal outcomes and all fold-specific predictions have been frozen."""
from common import *
from panel import Panel
from score import load,rates
from math_link import RULES
from augment import ADD,PREV,MATH
from estimates import paired,describe
def run(out,fit='repeat_fit01',train='ms_train01',ext='ms_ext01',draws='5000'):
    run=source(fit);lock=source(read(run/'settings.json')['lock'])
    assert not read(run/'verified.json')['smoke']
    tr=source(train);ex=source(ext)
    checkfile(HERE/'estimates.py',read(source('score_check01')/'config.json')['code']['estimates.py'])
    sign(out,[z/'status.json' for z in [run,lock,tr,ex,source('score_check01')]])
    for z in rows(run/'checks.jsonl'):
        checkfile(run/z['r']/f"{z['f']}_{z['month']}_w.npz",z['weights'])
    p=Panel()
    labels={r:{x['i']:x for x in rows(lock/f'outcomes_{r}.jsonl')} for r in RULES}
    meta={x['i']:x for x in rows(lock/'samples.jsonl')}
    preds=list(rows(run/'samples.jsonl'));summary={};logs=[]
    for sp in SPLITS:
        prior,old,_=load(p,tr if sp=='train' else ex,'B',sp)
        for r in RULES:
            grp=sorted([x for x in preds if x['r']==r and x['split']==sp],key=lambda v:v['i'])
            i=np.array([x['i'] for x in grp]);j=np.array([x['j'] for x in grp])
            assert len(i)==len(set(j))==read(lock/'summary.json')[r][sp]['counted']
            assert all(labels[r][z['i']]['j']==z['j'] and p.t[z['i']]<p.t[z['j']] and z['y']==1-p.y[z['j']] for z in grp)
            u=p.u[i];y=1-p.y[j];h=np.array([x['peer'] for x in grp])
            probs={k:np.asarray([z['probs'][k] for z in grp]) for k in grp[0]['probs']}
            flags={k:np.asarray([z['flags'][k] for z in grp],np.uint8) for k in grp[0]['flags']}
            active=np.array([z['active'] for z in grp])
            tied=np.array([meta[a][r]['first_ties']>1 for a in i])
            same=np.array([z['intact'] for z in grp])
            if r=='fixed':
                assert same.all() and np.array_equal(prior['i'],i) and np.array_equal(prior['y'],y) and np.array_equal(h,prior['peer'])
                errs={k:np.abs(probs[k]-old[k]).max() for k in ['total','opportunity','path','path_opp','tag','tag_opp','path_rotate','path_other']}
                assert max(errs.values())<5.e-5,errs
                logs.append(dict(split=sp,disagreement=errs))
            main=[('total','opportunity'),('tag','tag_opp'),('path','path_opp'),('static','path'),('exposure','static'),
                  ('joint','total'),('joint','path'),('same_role','operation'),('same_condition_role','same_role')]+[(k,'exposure') for k in MATH]
            main+=[(k,k+'_'+kind) for k in PREV+MATH for kind in ADD]
            subsets={'all':np.ones(len(i),bool),'untied':~tied,'tied':tied}
            if r!='fixed':subsets.update(intact=same,changed=~same)
            for name,take in subsets.items():
                path=f'{r}_{sp}_{name}'
                if not take.any():
                    summary[path]={'n':0};continue
                z={k:v[take] for k,v in probs.items()}
                cmp=main.copy()
                if name=='intact':
                    ix=np.searchsorted(prior['i'],i[take])
                    assert np.array_equal(prior['i'][ix],i[take]) and np.array_equal(prior['y'][ix],y[take])
                    for k in ['total','path','path_opp']:
                        z['original_'+k]=old[k][ix]
                    cmp.extend([('total','original_total'),('path','original_path'),('original_path','original_path_opp')])
                v=describe(y[take],z,u[take],p.t[i[take]],h[take],p.cluster[j[take]])
                v['rates']=rates({k:t[take] for k,t in flags.items()},u[take])
                v['constant_rows']=np.sum(~active[take])
                v['ci']=paired(u[take],p.cluster[j[take]],y[take],z,cmp,int(draws))
                v['tied']=int(tied[take].sum());v['intact']=int(same[take].sum())
                for cand,base in cmp:
                    assert abs(v['loss'][cand]-v['loss'][base]-v['ci']['loss'][cand+'-'+base]['point'])<1e-11
                save(out/(path+'.json'),v)
                summary[path]=dict(n=v['n'],users=v['people'],mixed=v['within']['people'],ties=v['tied'],intact=v['intact'],
                    errors=v['errors'],constant=v['constant_rows'],base=v['loss']['total'],exposure=v['loss']['exposure'],joint=v['loss']['joint'],
                    diff=v['ci']['loss']['joint-exposure'])
            print(sp,r,len(i),int(tied.sum()),int(same.sum()),flush=True)
    save(out/'summary.json',summary);save(out/'verified.json',dict(parity=logs,draws=draws))
