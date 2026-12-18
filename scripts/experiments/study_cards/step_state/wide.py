"""Frozen monthly peer-aware replay, with untouched public replications."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import sklearn
from . import DIR,ROOT,SEED
from .io import sha,write,lines,rows,read,use
from .stream import full_data,COL,P,A,T,PEER,J,O,L,G,X,idx
from .signals import days
OP=[v for v in O if v!='leaf_gap'] # same as last_leaf_delay
CORE=P+A+T+PEER+J
SETS={'A':P+A,'T':P+A+T,'J0':P+A+T+PEER,'J':CORE,
      'P':P+PEER+OP,'O':CORE+OP,'L':CORE+OP+L,'G':CORE+OP+L+G,'X':CORE+OP+L+G+X}

def lr(x,y,z):
    from ..math_state.predict_history import model
    return model(x,y,z)

def category(it,qm,ev):
    leaf=np.array([it[e['q']]['tags'][-1] for e in ev],object)
    coarse=np.array([it[e['q']]['tags'][0] for e in ev],object)
    kc=[qm.get(e['q'],{}).get('kc',[]) for e in ev]
    return leaf,coarse,kc

def pair(F,y,cat,tr,te,D,B):
    leaf,coarse,kc=cat
    def level(rows):
        return [{'m='+coarse[j]:.15,'l='+leaf[j]:.15} for j in rows]
    def math(rows):
        return [{a:.15 for a in kc[j]} for j in rows]
    def pfa(rows):
        return [{'k='+leaf[j]:1.,'r='+leaf[j]:np.rint(np.expm1(F[j,COL.index('success')])),
            's='+leaf[j]:np.rint(np.expm1(F[j,COL.index('failure')]))} for j in rows]
    def encode(f):
        dv=DictVectorizer()
        return dv.fit_transform(f(tr)),dv.transform(f(te))
    tags=encode(level);ops=encode(math);win=encode(pfa)
    raw=F[tr]
    scaler=StandardScaler().fit(raw)
    blocks=[.1*scaler.transform(a) for a in (raw,F[te])]
    for a,b in zip(blocks,(raw,F[te])):a[:,idx(L+X)]=b[:,idx(L+X)]*.5
    scores={'Rasch':F[te,COL.index('rasch')]}
    diagnostics={}
    for arm,names in SETS.items():
        positions=idx(names)
        a,b=[hstack([tags[i],block[:,positions]]+([ops[i]] if arm in ('G','X') else []),format='csr')
             for i,block in enumerate(blocks)]
        clf,scores[arm],diagnostics[arm]=lr(a,y[tr],b)
        if arm in ('L','X'):
            for alt,dest in [('D',D),('B',B)]:
                values=blocks[1].copy()
                selected=L if arm=='L' else X
                values[:,idx(selected)]=.5*(dest[te,:12] if arm=='L' else dest[te,12:])
                repl=hstack([tags[1],values[:,positions]]+([ops[1]] if arm=='X' else []),format='csr')
                c=clf.predict_proba(repl)[:,1]
                locked=(values[:,positions]==blocks[1][:,positions]).all(1)
                assert np.allclose(c[locked],scores[arm][locked],atol=1e-12,rtol=0)
                scores[(alt if arm=='L' else arm+alt)]=c
            other=clf.coef_[0,tags[0].shape[1]:][:len(positions)]
            diagnostics[arm]['residual']={name:float(v) for name,v in zip(names,other,strict=True) if name in L+X}
    _,scores['PFA'],diagnostics['PFA']=lr(win[0],y[tr],win[1])
    for arm in ('J','L'):
        pos=idx(SETS[arm])
        tree=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,l2_regularization=2,
                                    early_stopping=False,random_state=SEED)
        tree.fit(F[tr][:,pos],y[tr])
        assert tree.n_iter_==100
        scores['GB'+arm]=tree.predict_proba(F[te][:,pos])[:,1]
    return scores,diagnostics

def worker(arg):
    out,mode,folder,s=arg
    start=monotonic()
    fold=s['fold']
    ev,y,people,it,qm=full_data(mode=='external')
    y=np.asarray(y)
    cat=category(it,qm,ev)
    data=np.load(use(folder,f'fold{fold}.npz'),allow_pickle=False)
    F,D,B,donor,src=[data[x] for x in ('features','swap','rotate','donor','source')]
    train=set(s['train']);held=set(s['held'])
    assert not train&held and max(train)<=420
    assert len(F)==len(ev)
    assert set(e['i'] for e in ev if e['first'] and e['u'] in held and e['t'][:7] in MONTHS)==set(data['test'])
    for e,peers in zip(ev,src,strict=True):
        for z in peers:
            if z>=0:assert ev[z]['t']<e['t'] and ev[z]['u'] in train
    stats=[];pred=[];cells=[]
    for month in (MONTHS[:1] if mode=='smoke' else MONTHS):
        tr=np.array([r['i'] for r in ev if r['first'] and r['u'] in train and r['t'][:7]<month])
        te=np.array([r['i'] for r in ev if r['first'] and r['u'] in held and r['t'][:7]==month])
        if mode=='smoke':
            tr=tr[:2000];te=te[:80]
        assert max(ev[j]['t'] for j in tr)<min(ev[j]['t'] for j in te)
        scores,check=pair(F,y,cat,tr,te,D,B)
        key=f'{month}_{fold}'
        stats.append(dict(fold=key,n=len(tr),test=len(te),gradients=check))
        cells.append(dict(fold=key,train=tr.tolist(),test=te.tolist()))
        for j,i in enumerate(te):
            e=ev[i];q=e['q']
            pred.append(dict(**e,fold=key,y=int(y[i]),cluster=it[q]['cluster'],coded=q in qm,peer=int(round(np.expm1(F[i,COL.index('q_n')]))),
                donor=int(donor[i]),changed=bool(np.any(D[i,:12]!=F[i,idx(L)])),rotated=bool(np.any(B[i,:12]!=F[i,idx(L)])),
                p={arm:float(x[j]) for arm,x in scores.items()}))
        print(fold,month,len(tr),len(te),round(monotonic()-start,1),flush=True)
    lines(out/f'splits{fold}.jsonl',cells)
    lines(out/f'steps{fold}.jsonl',stats)
    lines(out/f'pred{fold}.jsonl',pred)
    return fold

MONTHS=[f'2021-0{m}' for m in range(1,6)]
def run(out,mode,folder,smoke=None):
    info=read(use(folder,'settings.json'))
    spec=dict(features=info,weights='fixed before fitting',seed=SEED,methods=SETS,
            code=sha(DIR/'wide.py'),sklearn=sklearn.__version__,months=MONTHS)
    write(out/'settings.json',spec)
    assert info['code']==sha(DIR/'stream.py')
    groups=rows(use(folder,'samples.jsonl'))
    if mode=='smoke':groups=groups[:1]
    else:assert mode in ('full','external') and spec==read(use(smoke,'settings.json'))
    lines(out/'samples.jsonl',groups)
    tasks=[(out,mode,folder,s) for s in groups]
    if len(tasks)>1:
        with ProcessPoolExecutor(max_workers=3) as pool:folds=list(pool.map(worker,tasks))
    else:folds=[worker(tasks[0])]
    res=[r for f in folds for r in rows(out/f'pred{f}.jsonl')]
    assert len(set(r['i'] for r in res))==len(res)
    if mode=='full':assert len(res)==49096
    if mode=='external':assert len(res)==29184
    lines(out/'predictions.jsonl',sorted(res,key=lambda x:x['i']))
    print(mode,len(res))
