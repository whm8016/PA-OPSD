"""Time-locked features on previously visited items. Runs on CPU, no external calls."""
from collections import defaultdict, Counter
from datetime import datetime
from itertools import groupby
import math,re
from math import log1p,exp
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np
from .io import rows,sha,lines,read,write,use
from . import DIR,ROOT
from .signals import bucket

def full_data(extra=False):
    ev=rows(use('inventory01','events.jsonl'))
    y=rows(use('inventory01','labels.jsonl'))
    p=rows(use('inventory01','samples.jsonl'))
    if extra:
        ev+=rows(use('replica01','events.jsonl'))
        y+=rows(use('replica01','labels.jsonl'))
        p+=rows(use('replica01','samples.jsonl'))
    assert all(i==x['i']==z['i'] for i,(x,z) in enumerate(zip(ev,y,strict=True)))
    it={v['q']:v for v in rows(use('replica01' if extra else 'inventory01','items.jsonl'))}
    qm={v['q']:v for v in rows(use('algebra02','qmatrix.jsonl'))}
    return ev,[r['y'] for r in y],p,it,qm

@lru_cache(maxsize=80000)
def day(t):
    return (datetime.fromisoformat(t)-datetime(2020,1,1)).total_seconds()/86400

def timeblocks(ev):
    for t,g in groupby(sorted(ev,key=lambda e:(e['t'],e['u'],int(e['q']),e['i'])),key=lambda e:e['t']):
        yield t,list(g)

def chronology(ev,y,fitted,it):
    # Student/user and item easiness updates share residuals; only fitted users update item/leaf populations.
    person=defaultdict(float);item=defaultdict(float)
    attempts=Counter();reply=Counter();n=Counter();success=Counter()
    user_n=Counter();item_last={};leaf_last={}
    prob=np.zeros(len(ev));feats=np.zeros((len(ev),11));source=np.full((len(ev),2),-1,dtype=np.int32)
    for t,batch in timeblocks(ev):
        du=defaultdict(list);dq=defaultdict(list)
        for e in batch:
            i,u,q=e['i'],e['u'],e['q']
            leaf=it[q]['tags'][-1]
            rate=(success[leaf]+8)/(n[leaf]+10)
            peer=(reply[q]+6*rate)/(attempts[q]+6)
            prob[i]=1/(1+exp(-(1.36+person[u]+item[q])))
            assert all(z['t']<t and z['u'] in fitted for z in (item_last.get(q),leaf_last.get(leaf)) if z)
            source[i]=[item_last.get(q,{}).get('i',-1),leaf_last.get(leaf,{}).get('i',-1)]
            feats[i]=[log1p(attempts[q]),peer,item[q],log1p(n[leaf]),rate,attempts[q]>0,attempts[q]>=10,
                      log1p(day(t)-day(item_last[q]['t'])) if attempts[q] else -1.,
                      person[u],prob[i],attempts[q]]
        # No user, including a peer, observes any result from the current timestamp while predicting.
        for e in batch:
            if not e['first']:continue
            i,u,q=e['i'],e['u'],e['q']
            leaf=it[q]['tags'][-1]
            r=y[i]-prob[i];du[u].append(r)
            if u in fitted:
                dq[q].append(r)
                reply[q]+=y[i];attempts[q]+=1;success[leaf]+=y[i];n[leaf]+=1
                item_last[q]=e;leaf_last[leaf]=e
        for u,r in du.items():
            person[u]+=.36*sum(r)/((1+user_n[u]/24)**.5*len(r)**.35)
            user_n[u]+=len(r)
        for q,r in dq.items():
            item[q]+=.52*sum(r)/((1+(attempts[q]-len(r))/12)**.5*len(r)**.35)
    assert (prob>0).all() and (prob<1).all()
    return feats,source

def grams(s):
    t=re.sub(r'\d+(?:\.\d+)?','#',s)
    return set(t[i:i+2] for i in range(len(t)-1))

def relation(it,qm):
    bodies={q:grams(v['body']) for q,v in it.items()}
    tags={q:tuple(v['tags']) for q,v in it.items()}
    @lru_cache(maxsize=350000)
    def get(q,h):
        a,b=tags[q],tags[h]
        shared=a[0]==b[0]
        path=len(a)>1 and len(b)>1 and a[:2]==b[:2]
        leaf=a[-1]==b[-1]
        overlap=len(bodies[q]&bodies[h])
        similar=overlap>=4 and 2*overlap>=.32*(len(bodies[q])+len(bodies[h]))
        same=it[q]['cluster']==it[h]['cluster']
        k=bucket(qm.get(q),qm.get(h))
        # Two levels of tags, exact leaf, lexical alignment, same template and format.
        return tuple(i for i,ok in enumerate((shared,path,leaf,similar,same,it[q]['kind']==it[h]['kind'])) if ok),k
    return get

# Columns per row. Item history is predicted online; no per-question offsets estimated on holdout users.
P=['choice','figure','length','digits','taglen','effort','batches','lag','today','leaf_n','last_leaf_delay','leaf_today']
A=['total_acc','batch_mean','last','recent3','recent15','recent40','same_day']
T=['success','failure','leaf_acc','leaf_last','leaf_recent']
PEER=['q_n','peer','ease','topic_n','topic_acc','known','frequent','qlag']
J=['theta','rasch','avg_ease','recent_ease','avg_r','recent_r','previous_r','day_r']
NAMES=['top','path','leaf','lex','cluster','format','exact','newgoal','newcond','both','cross']
S=lambda ns:[k+'_'+n for k in ns for n in ('support','gap')]
R=lambda ns:[k+'_'+n for k in ns for n in ('r','rec')]
O=S(NAMES[:6]);L=R(NAMES[:6]);G=S(NAMES[6:]);X=R(NAMES[6:])
COL=P+A+T+PEER+J+O+L+G+X
def idx(names):return [COL.index(n) for n in names]

def collect(ev,y,people,it,qm,fitted):
    z,src=chronology(ev,y,fitted,it)
    rel=relation(it,qm)
    features=np.zeros((len(ev),len(COL)))
    rotate=np.zeros((len(ev),len(L+X)))
    plain={q:[int(v['kind']=='单选'),int('[图]' in v['body']),log1p(len(v['body'])),
              log1p(len(re.findall(r'\d+',v['body']))),len(v['tags'])] for q,v in it.items()}
    # One row per first attempt. All actions from a timestamp are scored before any updates.
    for u,grp in groupby(ev,lambda r:r['u']):
        past=[];batches=[];leafhist=defaultdict(list)
        for t,seq in groupby(grp,lambda r:r['t']):
            now=day(t);today=int(now)
            same=[a for a in batches if int(a[0])==today]
            def rate(b,ix,w,prior):return (sum(h[ix] for h in b)+w*prior)/(len(b)+w)
            vals=[rate(v,1,1.,.8) for v in (batches,batches[-1:],batches[-3:],batches[-15:],batches[-40:],same)]
            vals.insert(0,(sum(h[4] for h in past)+4)/(len(past)+5))
            eff=[log1p(len(past)),log1p(len(batches)),log1p(now-batches[-1][0]) if batches else -1,log1p(len(same))]
            aux=[rate(batches,2,1.,0.),rate(batches[-5:],2,1.,0.)]+[rate(v,3,3.,0.) for v in (batches,batches[-5:],batches[-1:],same)]
            here=sorted([e for e in seq if e['first']],key=lambda e:int(e['q']))
            for e in here:
                i,q=e['i'],e['q']
                lh=leafhist[it[q]['tags'][-1]]
                ok=sum(h[2] for h in lh);nn=sum(h[3] for h in lh)
                leaf=[log1p(nn),log1p(now-lh[-1][0]) if lh else -1,log1p(sum(v[3] for v in lh if int(v[0])==today))]
                ts=[log1p(ok),log1p(nn-ok)]+[rate(v,1,3.,.8) for v in (lh,lh[-1:],lh[-3:])]
                groups=[{} for _ in NAMES]
                for h,t0,res,alt,_ in past:
                    levels,k=rel(q,h)
                    for j in (levels+(6+k,) if k>=0 else levels):
                        b=groups[j].get(t0)
                        if b is None:groups[j][t0]=[1,res,alt]
                        else:b[0]+=1;b[1]+=res;b[2]+=alt
                support=[];real=[];shift=[]
                for group in groups:
                    support.extend((log1p(len(group)),log1p(now-next(reversed(group))) if group else -1.))
                    real.extend((sum(v/n for n,v,w in group.values())/(len(group)+4),
                         sum(v/n for n,v,w in list(group.values())[-3:])/(min(len(group),3)+3)))
                    shift.extend((sum(w/n for n,v,w in group.values())/(len(group)+4),
                         sum(w/n for n,v,w in list(group.values())[-3:])/(min(len(group),3)+3)))
                features[i]=plain[q]+eff+leaf+vals+ts+list(z[i,:10])+aux+support[:12]+real[:12]+support[12:]+real[12:]
                rotate[i]=shift
            if not here:continue
            ids=[e['i'] for e in here];v=defaultdict(list)
            for j,e in enumerate(here):
                i=e['i'];q=e['q']
                past.append((q,now,y[i]-z[i,9],y[ids[(j+1)%len(ids)]]-z[i,9],y[i]))
                v[it[q]['tags'][-1]].append(y[i])
            for leaf,b in v.items():leafhist[leaf].append((now,sum(b)/len(b),sum(b),len(b)))
            batches.append((now,sum(y[i] for i in ids)/len(ids),sum(z[i,2] for i in ids)/len(ids),
                            sum(y[i]-z[i,9] for i in ids)/len(ids)))
    assert len(COL)==len(set(COL)) and np.isfinite(features).all() and np.isfinite(rotate).all()
    return features,rotate,src

def donors(ev,F,fitted):
    # Find previous training learners with a matching opportunity count for a given channel.
    # No test subject supplies data to another subject. The history is public at prediction time.
    dest=F[:,idx(L+X)].copy()
    support=F[:,idx(O+G)][:,::2]
    rate=F[:,COL.index('total_acc')]
    who=np.full(len(ev),-1,np.int32)
    pool=defaultdict(list)
    for t,block in timeblocks(ev):
        for e in block:
            if e['u'] in fitted or not e['first']:continue
            i=e['i'];cand=pool[e['q']]
            if not cand:continue
            same=support[cand]==support[i]
            sizes=(same*support[i]).sum(1)
            if max(sizes)<=0:continue
            # most equal nonzero opportunities, most similar overall accuracy, most recent
            ok=np.flatnonzero(sizes==max(sizes))[::-1]
            k=ok[np.argmin(np.abs(rate[np.asarray(cand)[ok]]-rate[i]))]
            j=who[i]=cand[k]
            mask=same[k].repeat(2)
            dest[i,mask]=dest[j,mask]
            assert ev[j]['t']<t and ev[j]['u'] in fitted and ev[j]['q']==e['q']
        for e in block:
            if e['first'] and e['u'] in fitted:pool[e['q']].append(e['i'])
    return dest,who

def worker(arg):
    folder,mode,fold=arg
    start=monotonic()
    out=ROOT/folder
    ev,y,p,it,qm=full_data(mode=='external')
    if mode=='smoke':
        ev=ev[:199*25];p=p[:25];y=y[:len(ev)]
    train={v['u'] for v in p if v['user_fold']<5 and v['user_fold']!=fold}
    held={v['u'] for v in p}-train
    assert not train&held
    F,B,sources=collect(ev,y,p,it,qm,train)
    D,donor=donors(ev,F,train)
    test=[e['i'] for e in ev if e['u'] in held and e['first'] and '2021-01'<=e['t'][:7]<='2021-05']
    np.savez_compressed(out/f'fold{fold}.npz',features=F,rotate=B,swap=D,donor=donor,source=sources,test=test)
    return dict(fold=fold,train=sorted(train),held=sorted(held),n=len(test),has_peer=int((F[test,COL.index('known')]>0).sum()),
                changed=int((D[test,:12]!=F[test][:,idx(L)]).any(1).sum()),seconds=round(monotonic()-start,1))

def run(out,mode,smoke=None):
    spec=dict(code=sha(DIR/'stream.py'),cols=COL,matrix=sha(use('algebra02','qmatrix.jsonl')),
              raw=sha(use('inventory01','events.jsonl')))
    write(out/'settings.json',spec)
    if mode=='smoke':folds=[0]
    else:
        assert mode in ('full','external') and spec==read(use(smoke,'settings.json'))
        folds=list(range(5)) if mode=='full' else [5]
    tasks=[(out.name,mode,k) for k in folds]
    results=[]
    if len(tasks)==1:results.append(worker(tasks[0]))
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:
            for r in pool.map(worker,tasks):
                results.append(r)
                print('done',r['fold'],r['n'],r['seconds'])
    lines(out/'samples.jsonl',results)
    print(mode,len(results),sum(r['n'] for r in results))
    if mode=='full':assert sum(r['n'] for r in results)==49096
    if mode=='external':assert sum(r['n'] for r in results)==29184
