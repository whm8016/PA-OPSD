"""Fixed gates on future disjoint students. Student and problem-level comparisons."""
from pathlib import Path
import sys,json
import numpy as np
from sklearn.metrics import roc_auc_score
from ..tutor_repair.task import read,write,digest,rows,add
def bins(vals,z):
    _,idx=np.unique(z,return_inverse=True)
    cnt=np.bincount(idx)
    return cnt,np.bincount(idx,weights=vals)/cnt
def delta(values,z,macro):
    cnt,v=bins(values,z)
    n=len(cnt)
    if macro:cnt=np.ones_like(cnt)
    rng=np.random.default_rng(1216)
    dist=[]
    for _ in range(50):
        ids=rng.integers(n,size=(200,n))
        dist.extend((v*cnt)[ids].sum(1)/cnt[ids].sum(1))
    return dict(n=n,difference=float(np.average(v,weights=cnt)),ci=np.percentile(dist,[2.5,97.5]).tolist())
def score(ds,names):
    assert ds
    ids=[t['u'] for t in ds]
    questions=[t['key'] for t in ds]
    y=np.asarray([t['y'] for t in ds])
    result=dict(n=len(y),people=len(set(ids)),items=len(set(questions)),correct=int(y.sum()),arms={})
    loss={}
    for name in names:
        p=np.array([t['p'][name] for t in ds])
        assert np.isfinite(p).all() and min(p)>0 and max(p)<1
        order=np.argsort(-p,kind='stable')
        keep=order[:len(y)//2]
        val=-np.log(np.where(y,p,1-p))
        loss[name]=val
        brier=(p-y)**2
        result['arms'][name]=dict(person=float(bins(val,ids)[1].mean()),logloss=float(val.mean()),
            brier=float(brier.mean()),auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
            top_n=len(keep),top_error=int((1-y[keep]).sum()),mean_prediction=float(p.mean()))
    compares={}
    for name in names:
        if name=='live':continue
        d=loss['live']-loss[name]
        compares[name]=dict(person=delta(d,ids,True),item=delta(d,questions,False))
    result['live_minus']=compares
    return result
def run(inp,fit,out):
    out.mkdir()
    cfg=read(fit/'run.json')
    assert cfg['inputs']==digest(inp/'attempts.jsonl') and cfg['sha']==digest(fit/'predictions.jsonl')
    allr=rows(fit/'predictions.jsonl')
    assert all('refit'+str(j) not in t['p'] for t in allr for j in range(1,4) if t['month']<=202100+j)
    versions=['base','live1','live2','live']
    parent='base'
    gates=[]
    for j in range(1,4):
        month=202101+j
        ds=[r for r in allr if r['group']=='g'+str(j) and r['month']==month]
        assert len({r['u'] for r in ds})<=40
        comp=sorted({parent,'base','refit'+str(j)})
        res=score(ds,comp+['live'])
        arms=res['arms']
        valid=all(arms['live']['person']<arms[arm]['person'] and arms['live']['top_error']<=arms[arm]['top_error'] for arm in comp)
        nextarm=versions[j] if valid else parent
        gates.append(dict(month=month,prior=parent,passed=valid,adopt=nextarm,score=res))
        print('gate',month,len(ds),res['people'],[(k,round(v['person'],5),v['top_error']) for k,v in arms.items()],nextarm)
        parent=nextarm
    write(out/'gates.json',gates)
    seen=set()
    fine=set()
    import itertools
    for line in (inp/'attempts.jsonl').open(encoding='utf8'):
        t=json.loads(line)
        if t['group']=='fit' and t['month']<=202103:seen.add(t['key'])
        if t['month']>=202104 and t['group']=='dev' and t['features'][5+3*8]>0:fine.add((t['u'],t['pos']))
    summary={}
    names=['rate','linear','base','cal','raw','refit3','fixed','live','inherited']
    for month in (202104,202105):
        d=[r for r in allr if r['group']=='dev' and r['month']==month]
        for r in d:
            if month==202105:r['p']['inherited']=r['p'][parent]
            add(out/'dev.jsonl',r)
        arms=names if month==202105 else names[:-1]
        res=score(d,arms)
        summary[str(month)]=res
        print('dev',month,len(d),res['people'],res['items'],res['correct'])
        for key,v in res['arms'].items():print(key,*(round(v[k],5) for k in ['person','logloss','brier','auc','top_error']))
        if month==202105:
            for label,sub in [('new',[r for r in d if r['key'] not in seen]),
                ('recent_success',[r for r in d if r['same_last']==1]),
                ('fine',[r for r in d if (r['u'],r['pos']) in fine]),('gap7',[r for r in d if r['gap']>=7])]:
                summary[label]=score(sub,arms) if len(sub)>=2 else dict(n=len(sub))
    write(out/'summary.json',summary)
    print('final',parent)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
