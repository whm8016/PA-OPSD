"""Read fixed saved probabilities. Evaluation is separate from the training code."""
from common import *
from model import SPEC,LAYERS,MATCH
from fit import FLAGS
from panel import Panel,REL
from estimates import paired,describe,holm
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

ID=('i','u','q','t','cluster','peer','y')
MAIN=[(k,k+'_opp') for k in ('path','op','goal')]
PREF=[('total','opportunity'),('tag','tag_opp'),('cond','cond_opp'),*MAIN,
      ('path','total'),('goal','total'),('path','legacy'),('goal','legacy'),
      ('only_path','only_tag'),('only_op','only_path'),('only_goal_one','only_cond_one'),
      ('only_content','only_path'),('only_path','common'),('only_goal_one','common')]
NEG=[(k,k+'_'+z) for k in LAYERS for z in ('other','rotate')]
NEG+=[(k+'_refit',k+'_all_'+z) for k in ('path','goal') for z in ('other','rotate')]
COMPARE=PREF+NEG
BRIEF=['opportunity','total','legacy','tag_opp','tag','path_opp','path','op_opp','op','cond_opp',
       'cond','goal_opp','goal','common','only_tag','only_path','only_content','only_op','only_cond_one','only_goal_one']
def arrays(src,task,fs,kind):
    data=defaultdict(list)
    for f in fs:
        path=src/f'{task}_{f}_{kind}.npz'
        with np.load(path) as a:
            for k in a.files:data[k].append(a[k])
    idx=np.argsort(np.concatenate(data['i']))
    return {k:np.concatenate(v)[idx] for k,v in data.items()}

def load(p,src,task,split):
    fs=range(5) if split=='train' else [5]
    d=arrays(src,task,fs,'pred');mask=arrays(src,task,fs,'masks')
    _,ok,y,ts,c=p.supervision(task)
    assert np.array_equal(d['i'],mask['i'])
    ids=d['i']
    target=p.u[ids]<=420 if split=='train' else (p.u[ids]<=560 if split=='stage' else p.u[ids]>560)
    info={k:d[k][target] for k in ID}
    sel=p.u<=420 if split=='train' else ((p.u>420)&(p.u<=560) if split=='stage' else p.u>560)
    i=info['i']
    assert np.array_equal(p.i[ok&sel],i)
    assert all(np.array_equal(v[i],info[name]) for v,name in [(p.u,'u'),(p.t,'t'),(p.q,'q'),(y,'y'),(c,'cluster')])
    pr={k:v[target] for k,v in d.items() if k not in ID}
    masks={k:v[target] for k,v in mask.items() if k!='i'}
    if task=='A':
        ref=SRC/('budget01' if split=='train' else 'budget_ext01')/'predictions.jsonl'
        sc=lambda v:1-v['p']['L']
    else:
        ref=BASE/('direct_train01' if split=='train' else 'direct_public01')/'predictions.jsonl'
        sc=lambda v:v['p']['local']
    checkfile(ref,read(p.lock/'inputs.json')[str(ref.relative_to(ROOT))])
    by={r['i']:sc(r) for r in rows(ref)}
    pr['legacy']=np.array([by[k] for k in i])
    return info,pr,masks

def rates(masks,u):
    out={}
    for k,v in masks.items():
        mask=np.unpackbits(v[:,None],axis=1,bitorder='little')[:,:len(FLAGS)].astype(bool)
        m=mask.sum(0)
        out[k]={name:dict(n=int(x),people=int(len(np.unique(u[mask[:,j]]))),share_all=x/len(u),
                share_eligible=(x/m[1] if m[1] and j>1 else None),share_supported=(x/m[0] if m[0] and j>0 else None)) for j,(x,name) in enumerate(zip(m,FLAGS))}
        assert not np.any(mask[:,1]&~mask[:,0]) and not np.any(mask[:,5]&~mask[:,1])
    return out
def worker(args):
    out,src,sp,task,B=args
    p=Panel()
    d,pr,m=load(p,src,task,sp)
    i,u,q,t,c,h,y=[d[k] for k in ID]
    prefix=f'{task}_{sp}'
    print(now(),prefix,len(i),'start',flush=True)
    stats=describe(y,pr,u,t,h,c)
    stats.update(rates=rates(m,u),task=task,split=sp,baseline='legacy L' if task=='A' else 'direct local',
                 close_on='strict past forecast peer rate of the query, not the unknown followup')
    save(out/(prefix+'.json'),stats)
    lines(out/(prefix+'_samples.jsonl'),(dict(i=j,u=p.u[j],q=p.q[j],t=int(p.t[j]),miss=y[l],cluster=c[l],
           probs={k:z[l] for k,z in pr.items()},flags={k:z[l] for k,z in m.items()}) for l,j in enumerate(i)))
    ci=paired(u,c,y,pr,COMPARE,B,True)
    for mname in ('loss','auc'):
        holm(ci[mname],['-'.join(x) for x in MAIN])
        for a,b in COMPARE:
            v=stats['loss'] if mname=='loss' else stats['within']['auc']
            assert abs(ci[mname][a+'-'+b]['point']-(v[a]-v[b]))<1.e-11
    if task=='B':ci['anchor_sensitivity']=paired(u,p.cluster[i],y,pr,MAIN,B)
    save(out/(prefix+'_ci.json'),ci)
    sub={}
    with np.load(source('features01')/'static0.npz') as z:counts=z['counts'][i,:,1]
    sets={'coded':p.coded[i],'eligible_math':p.eligible[i],'path_new':counts[:,REL.index('across')]>0,
          'no_tag_has_path':(counts[:,REL.index('tag')]==0)&(counts[:,REL.index('path')]>0),
          'same_operation':counts[:,REL.index('op')]>0,'same_direction':counts[:,REL.index('goal')]>0,
          'math_diff_path':counts[:,REL.index('otherctx')]>0}
    for k,mask in sets.items():
        if not mask.any():sub[k]=dict(n=0);continue
        z={n:pr[n][mask] for n in BRIEF}
        sub[k]=describe(y[mask],z,u[mask],t[mask],h[mask],c[mask],False)
        sub[k]['ci']=paired(u[mask],c[mask],y[mask],z,MAIN,B,False)
    save(out/(prefix+'_coverage.json'),sub)
    summary=dict(task=task,split=sp,n=len(i),people=stats['people'],within=stats['within']['people'],
         loss={k:stats['loss'][k] for k in BRIEF},main={k:ci['loss'][k] for k in ['-'.join(z) for z in MAIN]})
    print(now(),prefix,'done',flush=True)
    return summary
def run(out,train='train01',ext='external01',draws='5000',verify='score_check01'):
    assert read(source(verify)/'verified.json')['status']=='pass'
    checkfile(HERE/'estimates.py',read(source(verify)/'config.json')['code']['estimates.py'])
    tr=source(train);pub=source(ext)
    assert read(tr/'settings.json')==read(pub/'settings.json')
    sign(out,[tr/'status.json',pub/'status.json',source('lock01')/'status.json',source(verify)/'verified.json',source('features01')/'static0.npz'])
    save(out/'settings.json',dict(primary=MAIN,comparisons=COMPARE,draws=int(draws),seed=SEED,flags=FLAGS,metric='equal students, wrong=1, candidate minus reference'))
    args=[(out,tr if s=='train' else pub,s,t,int(draws)) for t in ('B','A') for s in ('stage','dev','train')]
    with ProcessPoolExecutor(3) as pool:res=list(pool.map(worker,args))
    save(out/'summary.json',res)
    print('completed',[(k['task'],k['split'],k['n']) for k in res])
