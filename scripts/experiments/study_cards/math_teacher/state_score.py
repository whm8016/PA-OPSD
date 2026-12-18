"""Paired AUC with equal weight per target learner (secondary: per item). No model refit."""
from collections import Counter,defaultdict
import numpy as np
from . import ROOT
from .ship import pin
from ..math_state.common import checked,lines
from ...tutor_repair.task import read,write,rows,digest
ARMS=("window","control","own","swap")
VS=((2,1),(2,3),(1,0),(2,0))
NAMES=[ARMS[a]+"-"+ARMS[b] for a,b in VS]
B=2000

def ci(seq):
    return np.quantile(np.array(seq),[.025,.975],axis=0).T.tolist()

def pairs(data,who="student",match=False):
    blocks=defaultdict(lambda:[[],[]])
    for i,x in enumerate(data):
        blocks[x[who],x["key"] if match else "_"][x["y"]].append(i)
    pos=[];neg=[]
    for no,yes in blocks.values():
        if yes and no:
            pos.extend(np.repeat(yes,len(no)))
            neg.extend(np.tile(no,len(yes)))
    return np.array(pos,int),np.array(neg,int)

def summary(data,who="student",match=False,boot=False,saved=None):
    pos,neg=pairs(data,who,match)
    targets=np.asarray([r[who] for r in data])
    total=len(set(targets))
    if not len(pos):return dict(total=total,eligible=0,pairs=0)
    unique,ids=np.unique(targets[pos],return_inverse=True)
    assert np.array_equal(targets[pos],targets[neg])
    if match:
        assert all(data[a]["key"]==data[b]["key"] and data[a]["month"]==data[b]["month"] for a,b in zip(pos,neg))
    denom=np.bincount(ids)
    v=np.asarray([[r["p"][a] for a in ARMS] for r in data])
    d=v[pos]-v[neg]
    values=(d>0)+.5*(d==0)
    grouped=np.array([np.bincount(ids,weights=x)/denom for x in values.T]).T
    diff=np.array([values[:,i]-values[:,j] for i,j in VS])
    delta=np.array([grouped[:,i]-grouped[:,j] for i,j in VS]).T
    result=dict(total=total,eligible=len(unique),pairs=len(pos),ties=dict(zip(ARMS,(d==0).sum(0).tolist())),
        auc=dict(zip(ARMS,grouped.mean(0).tolist())),
        delta={name:dict(point=float(col.mean()),wins=int((col>0).sum()),losses=int((col<0).sum()),
                      ties=int((col==0).sum())) for name,col in zip(NAMES,delta.T)})
    if saved is not None:
        lines(saved,[dict(id=k,n=count,auc=dict(zip(ARMS,vals))) for k,count,vals in
                   zip(unique.tolist(),denom.tolist(),grouped.tolist())])
    if not boot:return result
    # Resample intact learners. Resample item clusters separately, with replacement;
    # duplicate each event according to its cluster count, then rebuild within-learner pairs.
    assert who=="student"
    rng=np.random.default_rng(1218)
    per_student=ci(delta[rng.integers(len(unique),size=(B,len(unique)))].mean(axis=1))
    cls,idx=np.unique([r["cluster"] for r in data],return_inverse=True)
    left,right=idx[pos],idx[neg]
    xdraws=[];active=[]
    for repetition in range(B):
        m=rng.integers(len(cls),size=len(cls))
        count=np.bincount(m,minlength=len(cls))
        weight=count[left]*count[right]
        w=np.bincount(ids,weight,minlength=len(unique))
        ok=w>0
        assert ok.any()
        xdraws.append([(np.bincount(ids,weight*f,minlength=len(unique))[ok]/w[ok]).mean() for f in diff])
        active.append(int(ok.sum()))
    per_cluster=ci(xdraws)
    result.update(B=B,clusters=len(cls),min_eligible=min(active),max_eligible=max(active))
    for name,s,c in zip(NAMES,per_student,per_cluster):
        result["delta"][name].update(learner=s,cluster=c)
    return result

def loss(data):
    pr=np.asarray([[r["p"][a] for a in ARMS] for r in data])
    assert ((0<pr)&(pr<1)).all()
    truth=np.asarray([r["y"] for r in data],int)
    ids,ix=np.unique([r["student"] for r in data],return_inverse=True)
    y=-np.log(np.where(truth[:,None],pr,1-pr))
    group=np.asarray([np.bincount(ix,v)/np.bincount(ix) for v in y.T]).T
    return dict(n=len(data),students=len(ids),logloss=dict(zip(ARMS,group.mean(0).tolist())),
                   event_loss=dict(zip(ARMS,y.mean(0).tolist())))

def run(out,name):
    config=read(pin(name,"inputs.json"))
    assert config["plan"]==digest(ROOT/"执行锁定.md")
    data=rows(pin(name,"predictions.jsonl"))
    assert len(data)==len({r["index"] for r in data})==8851
    previous=read(checked("ranking01","results.json"))
    assert all(t["substituted"]==(t["own"]!=t["swapped"]) for t in data)
    counts=dict(events=len(data),students=len(set(t["student"] for t in data)),items=len(set(t["q"] for t in data)),
             clusters=len(set(t["cluster"] for t in data)),eligible=sum(t["eligible"] for t in data),
             donor=sum(t["donor"] is not None for t in data),changed=sum(t["substituted"] for t in data))
    record=dict(seed=1218,api=0,boot=B,fit=name,source=digest(pin(name,"predictions.jsonl")),counts=counts,full=loss(data))
    lines(out/"samples.jsonl",data)
    for who in ("student","q"):
        for match in (False,True):
            key=who+("_matched" if match else "_all")
            r=summary(data,who,match,who=="student",out/(key+".jsonl"))
            for k in ("eligible","pairs","total"):
                assert previous[key][k]==r[k]
            assert abs(previous[key]["auc"]["window"]-r["auc"]["window"])<1e-10
            record[key]=r
            print(key,r["eligible"],r["pairs"],r["auc"],r["delta"]["own-control"],r["delta"]["own-swap"],flush=True)
    sub={}
    for k in ("eligible","substituted","flow","ratio","design","audit","unsupported","has_donor","same_value"):
        s=[x for x in data if x.get(k) is True or x["stratum"]==k or x["split"]==k or
           (k=="unsupported" and not x["eligible"]) or (k=="has_donor" and x["donor"]!=None) or
           (k=="same_value" and x["donor"]!=None and not x["substituted"])]
        if s:sub[k]=dict(student=summary(s),q=summary(s,"q"),**loss(s))
    record["exploratory"]=sub
    criterion={k:all(min(record[k]["delta"][c][j])>0 for c in NAMES[:2] for j in ("learner","cluster"))
              for k in ("student_all","student_matched")}
    criterion["loss"]=record["full"]["logloss"]["own"]<=record["full"]["logloss"]["control"]
    record["criterion"]=criterion
    record["supported"]=all(criterion.values())
    write(out/"results.json",record)
    print(counts,record["full"],criterion,flush=True)
