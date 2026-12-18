"""Five frozen joint-group folds. Labels are only from the 420-person SFT partition."""
from .prepare import BASE,root,sys,data,src,dump,lines,Path,packet
from ..harness.experiment import summary
from ..harness.paired_fit import features,fit_pair,readout,router,T
from ..harness.harness import classifier
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
from scipy.special import softmax
import joblib,numpy as np,sklearn

WEIGHTS=(0,.1,.3,1.)
def estimators(records,train,y,items,save=None):
    X=tuple(np.array([r[name] for r in records]) for name in ('text','hist','core','changes','changes'))
    vs,transform=features(X,train)
    basic=vs[0]
    scaled=transform[1][2].transform(X[3])
    core=X[2]
    tree=router.fit_tree(core[train][:,[0,1,6,3,4,5]],y[train],2,16)
    preds={};checks={};models={}
    for weight in WEIGHTS:
        z=basic if weight==0 else hstack([basic,weight*scaled],format='csr')
        clf,_=fit_pair(z,y,items,train,0)
        name=str(weight)
        preds[name]=readout(tree,core,clf.predict(z))
        models[name]=clf
        target=np.searchsorted(clf.classes_,y[train])
        assert len(clf.classes_)==4
        wt=len(train)/(4*np.bincount(target)[target])
        def grad(p,w):
            residual=(p-np.eye(4)[target])*wt[:,None]
            g=(z[train].T@residual).T+w
            return float(np.linalg.norm(np.c_[g,residual.sum(0)])/wt.sum())
        a=grad(np.full((len(train),4),.25),0.)
        b=grad(clf.predict_proba(z[train]),clf.coef_)
        assert a>b and np.isfinite(b) and max(clf.n_iter_)<clf.max_iter
        assert np.allclose(clf.predict_proba(z),softmax(z@clf.coef_.T+clf.intercept_,axis=1))
        checks[name]=dict(initial=a,final=b,iterations=int(max(clf.n_iter_)),norm=float(np.linalg.norm(clf.coef_)),
                          new_norm=float(np.linalg.norm(clf.coef_[:,basic.shape[1]:])))
    if save:
        joblib.dump(dict(models=models,transform=transform,tree=tree),save)
    return preds,checks

def run(out,folder,mode):
    out.mkdir()
    p=BASE/folder
    config=data.read_json(p/'done.json')
    assert config['output']==data.digest(p/'public.jsonl') and config['plan']==data.digest(BASE/'预案.md')
    assert config['features']==data.digest(Path(__file__).with_name('changes.py'))
    records=data.read_jsonl(p/'public.jsonl')
    truth=data.read_jsonl(src/'sft_memory_first.jsonl')
    old=data.read_jsonl(classifier/'oof420.jsonl')
    y=np.array([data.assistant_target(x)['diagnosis'] for x in truth])
    items=np.array([z['q'] for z in records])
    assert len(records)==700 and len(y)==len(old)==420
    assert [x['id'] for x in records[:420]]==[x['sample_id'] for x in truth]==[x['id'] for x in old]
    assert y.tolist()==[x['gold'] for x in old]
    folds=data.read_json(classifier/'selection420.json')['folds']
    assert len(folds)==5 and sorted(i for _,held in folds for i in held)==list(range(420))
    assert mode in ['smoke','formal']
    dump(out/'config.json',dict(api=0,seed=42,version=sklearn.__version__,weights=WEIGHTS,folds=folds,
        source=data.digest(p/'done.json'),train=data.digest(src/'sft_memory_first.jsonl'),
        code=data.digest(Path(__file__)),solver=data.digest(Path(__file__).parents[1]/'harness/paired_fit.py'),mode=mode))
    if mode=='smoke':
        ix=np.hstack([np.where(y==label)[0][:4] for label in np.unique(y)])
        res,check=estimators(records[:420],ix,y,items)
        dump(out/'smoke.json',dict(indices=ix.tolist(),stats=check,pred={k:z[ix].tolist() for k,z in res.items()}))
        print(check)
        return
    assert data.read_json(BASE/'smoke01/config.json')['code']==data.digest(Path(__file__))
    assert all(z['norm']>0 for z in data.read_json(BASE/'smoke01/smoke.json')['stats'].values())
    pred={str(w):np.empty(420,object) for w in WEIGHTS}
    diagnostics=[]
    for tr,te in folds:
        assert sorted(tr+te)==list(range(420))
        assert not any(data.overlaps([truth[i] for i in tr],[truth[i] for i in te]).values())
        z,check=estimators(records[:420],np.array(tr),y,items)
        for k,v in z.items():pred[k][te]=v[te]
        diagnostics.append(check)
    assert pred['0'].tolist()==[x['base0'] for x in old]
    perf={k:summary(y.tolist(),v.tolist()) for k,v in pred.items()}
    b=perf['0']
    choice=max((k for k,s in perf.items() if s['correct']>=b['correct'] and s['classes'][T]['correct']>=b['classes'][T]['correct']),
               key=lambda k:(perf[k]['macro_f1'],-float(k)))
    lines(out/'oof.jsonl',[dict(id=r['id'],q=r['q'],gold=y[i],pred={k:v[i] for k,v in pred.items()}) for i,r in enumerate(records[:420])])
    dump(out/'selection.json',dict(chosen=choice,stats=perf))
    print(choice,{k:[s['correct'],round(s['macro_f1'],5),s['classes'][T]['correct']] for k,s in perf.items()})
    res,check=estimators(records,np.arange(420),y,items,out/'model.joblib')
    lines(out/'blind.jsonl',[dict(id=r['id'],q=r['q'],base=res['0'][i],fixed=res['0.3'][i],selected=res[choice][i]) for i,r in enumerate(records) if i>=420])
    dump(out/'gradients.json',dict(folds=diagnostics,full=check))
    dump(out/'done.json',dict(api=0,hashes={p.name:data.digest(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
