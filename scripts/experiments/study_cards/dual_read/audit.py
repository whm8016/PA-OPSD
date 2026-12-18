"""Independent recomputation of selections, fitting residuals and score contrasts."""
from .freeze import BASE,PRIOR,PACK,load,read,sha,save,Path,verify,NAMES,PAIRS,sys
from scipy.stats import rankdata
from itertools import combinations
import numpy as np
import math

def check_weight(features,labels,fit):
    positive=[]
    for group,tags in zip(features,labels,strict=True):
        a=group[tags==1]
        b=group[tags==0]
        if not len(a) or not len(b):continue
        for i in a:
            for j in b:positive.append(i-j)
    norm=np.sqrt(features.var(axis=1).mean(0))
    assert np.allclose(norm,fit['scale'])
    z=np.asarray(positive)/norm
    w=np.array(fit['standard'])
    assert np.allclose(w/norm,fit['weight'])
    dv=.1*w-np.mean(z/(1+np.exp(z@w))[:,None],axis=0)
    loss=np.log(1+np.exp(-z@w)).mean()+.05*(w@w)
    assert abs(loss-fit['proof']['loss'])<1e-10 and np.linalg.norm(dv)<1e-9
    return dict(n=len(z),error=float(np.linalg.norm(dv)),loss=loss.item())
def grade(t):
    if t is None:return None
    return sum(t[k+'_score'] for k in ('history','strategy','coherence','comprehension'))/4
def choose(r,i):
    if r['image']:return i
    keep=[j for j in range(6) if r['flags'][j]['refs']==r['flags'][i]['refs']]
    m=np.array(r['math'])[keep];p=np.array(r['ped'])[keep]
    m0=r['math'][i];p0=r['ped'][i]
    ranks=np.array([rankdata(m),rankdata(p)]).T
    v=[(-min(ri),-sum(ri),-p[t],-m[t],r['h'][j],j) for t,(j,ri) in enumerate(zip(keep,ranks,strict=True)) if p[t]>p0 and m[t]>m0]
    return int(min(v)[-1]) if v else i
def delta(row,a,b):
    if a==b:return [0.,0.]
    x=grade(row['scores'][NAMES[a]]);y=grade(row['scores'][NAMES[b]])
    return [(x or 1)-(y or 5),(x or 5)-(y or 1)]
def audit(out):
    out.mkdir()
    folders=['ped02','train01','fit01','freeze01','apply01','score01','cal_score01']
    assert all(verify(BASE/f) for f in folders)
    rec=load(BASE/'score01/results.json')
    train=load(BASE/'fit01/features.json')
    model=load(BASE/'fit01/results.json')['all']
    arr,y=np.array(train['X']),np.array(train['labels'])
    old=load(PRIOR.parent/'tutor_switch_20261216_r1/fit02/train.json')
    assert np.array_equal(y[:,0],old['base']) and np.array_equal(y[:,1:].ravel(),old['pairs'])
    weight=check_weight(arr,y,model['model'])
    check=[]
    for fold in model['folds']:
        test=fold['test'];rest=list(sorted(set(range(len(arr)))-set(test)))
        assert not {train['stems'][v] for v in test}&{train['stems'][v] for v in rest}
        check.append(check_weight(arr[rest],y[rest],fold))
        assert np.allclose(arr[test]@fold['weight'],np.array(train['cv']['all'])[test])
    rows=read(BASE/'score01/paired.jsonl')
    choose0=read(BASE/'freeze01/choices.jsonl')
    choose1=read(BASE/'apply01/choices.jsonl')
    inputs=read(PACK/'public.jsonl')
    pp=read(BASE/'ped02/rows.jsonl')
    ledger={(r['j'],r['i']):r['value'] for r in pp if r['group']=='encode01'}
    assert len(pp)==860 and len(ledger)==516
    dp=[];cal=[];avg=[];hits=0;count=0;total=0
    for j,(r,t,u,x) in enumerate(zip(rows,choose0,choose1,inputs,strict=True)):
        assert r['id']==t['id']==u['id']==x['id'] and j==t['j']==u['j']
        six=[choose(t,i) for i in range(6)]
        assert six==[v['choices']['dual'] for v in t['multi']]
        assert NAMES[six[0]]==r['source']['dual']
        dp.append(delta(r,six[0],0))
        weights=np.bincount(six,minlength=6)-1
        lo=hi=0
        for i,b in enumerate(weights):
            s=grade(r['scores'][NAMES[i]])
            lo+=s*b if s is not None else min(b,5*b)
            hi+=s*b if s is not None else max(b,5*b)
        avg.append([lo/6,hi/6])
        pick=0
        if not t['image']:
            w=model['model']['weight']
            v=[]
            for i,s in enumerate(x['texts']):
                assert t['ped'][i]==ledger[j,i]
                v.append(w[0]*t['math'][i]+w[1]*ledger[j,i]+w[2]*math.log(1+len(s)))
            assert np.allclose(v,u['methods']['all']['score'][:6])
            pick=min(t['multi'][0]['allowed'],key=lambda i:(-v[i],i!=0,t['h'][i]))
            for i,k in combinations(range(6),2):
                agree=(t['ped'][i]-t['ped'][k])*(t['math'][i]-t['math'][k])>0
                hits+=int(agree);count+=1
        assert pick==u['methods']['all']['choice']
        cal.append(delta(r,pick,0))
        total+=int(six[0]!=0)
    assert count==1290 and rec['pairs']['any_same']['pairs']==hits
    assert np.allclose(np.mean(avg,axis=0),rec['average']['dual']['bounds'])
    assert np.allclose(np.mean(cal,axis=0),np.array(load(BASE/'cal_score01/results.json')['all']['content']['full']['bounds'])[:,4])
    assert np.allclose(np.mean(dp,axis=0),rec['origins']['dual'][0]['bounds'])
    qids=sorted({r['qid'] for r in rows})
    samples=np.random.default_rng(42).multinomial(len(qids),[1/len(qids)]*len(qids),size=10000)
    reps=samples[:,[qids.index(r['qid']) for r in rows]]
    means=(reps@np.array(dp))/reps.sum(1)[:,None]
    ci=[float(np.quantile(means[:,i],p)) for i,p in enumerate((.025,.975))]
    assert np.allclose(ci,rec['origins']['dual'][0]['ci'])
    result=dict(fit=weight,folds=check,n=len(rows),q=len(qids),changed=total,full=np.mean(dp,axis=0).tolist(),
                ci=ci,cal=np.mean(cal,axis=0).tolist(),average=np.mean(avg,axis=0).tolist(),agree=hits,
                code=sha(Path(__file__)),files={f:sha(BASE/f/'done.json') for f in folders},api=0)
    save(out/'review.json',result)
    print('ok',len(rows),weight,ci)
if __name__=='__main__':
    assert __debug__
    audit(BASE/sys.argv[1])
