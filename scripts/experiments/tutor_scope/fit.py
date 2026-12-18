"""Fit a local history-scope learner from ordinary tutor messages only."""
from pathlib import Path
import sys,re
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.feature_extraction.text import HashingVectorizer
from .pack import (load,dump,write,rows,digest,card,REF,WORDS,salt)
SEEDS=[1216,42,314,2718,2026]
MODES=['dynamic','frozen','random','uncertain']
VEC=HashingVectorizer(analyzer='char',ngram_range=(1,3),n_features=32768,lowercase=False,alternate_sign=False,norm='l2')
def clean(t):
    return re.sub('[^\u4e00-\u9fff]','',REF.sub('',t).replace('小同学',''))
def features(strings):
    from scipy.sparse import hstack,csr_matrix
    return hstack([VEC.transform(map(clean,strings)),csr_matrix(np.ones((len(strings),1)))],format='csr')
def solve(X,y):
    K=(X@X.T).toarray()+np.eye(X.shape[0])
    w=X.T@cho_solve(cho_factor(K),y)
    def grad(a):
        v=X@a-y
        return (v@v+a@a)/2,X.T@v+a
    before,g=grad(np.zeros_like(w))
    norm=float(np.linalg.norm(g))
    h=1e-5*g/norm
    fd=(grad(h)[0]-grad(-h)[0])/2e-5
    after,g2=grad(w)
    assert abs(norm-fd)<1e-5 and after<before and np.linalg.norm(g2)<1e-7
    return w,dict(start=float(before),end=float(after),initial_grad=norm,fd=float(fd),final_grad=float(np.linalg.norm(g2)),norm=float(np.linalg.norm(w)))
def boundary(d):
    return max([j+1 for j,k in enumerate(d['refs']) if k]+[0])
def rules(d):
    c=d['c'];lo=boundary(d)
    z=dict(keep=0,ref=lo,sentence=next((j+1 for j,t in enumerate(c) if re.search('[。？！!?]|\\n',t)),len(c)),
           paragraph=next((j+1 for j,t in enumerate(c) if '\n' in t),len(c)))
    z['words']=lo;z['transition']=lo
    for j in range(lo,min(lo+4,len(c))):
        if not WORDS.search(c[j]):break
        z['words']=j+1
    for j in range(lo,min(lo+4,len(c))):
        if re.search(r'这道|现在|这里|咱们|我们|今天|这一|这次|[0-9]\.|先来|题目|接下来|看看',c[j]):break
        z['transition']=j+1
    return z

def fact(d):
    now,notes=card(d['public']);old={j for a in d['refs'] for j in a}
    usable=[u for u in notes if u['q']!=d['q'] and len({v['ok'] for v in notes if v['q']==u['q']})==1]
    if not usable:return dict(q=None,ok=None,lead='我们先看这道题。',age=None)
    shared=lambda u:[k for k in now['topics'] if k in u['topics'] and not k.endswith('模块')]
    best=max(usable,key=lambda u:(u['q'] in old,len(shared(u)),-u['age']))
    tag=shared(best);topic='关于'+tag[-1]+'的' if tag else ''
    result='答对了' if best['ok'] else '没有答对'
    lead=f"之前{topic}[{best['q']}]题，你{result}。"
    return dict(q=best['q'],ok=best['ok'],age=best['age'],lead=lead)
def apply(d,f,k,keep=False):
    if keep:return d['text']
    return f['lead']+'\n'+''.join(d['c'][k:])
def predict(values,lo):
    return lo+int(np.argmax(np.r_[0.,np.cumsum(values[lo:lo+4])]))
def select(pool,seen,order,data,size):
    chosen=[];stems=set();persons=set(seen)
    for j in sorted(pool,key=lambda j:order[j]):
        r=data[j]
        if r['stem'] in stems or r['i'] in persons:continue
        chosen.append(j);persons.add(r['i']);stems.add(r['stem'])
        if len(chosen)==size:break
    assert len(chosen)==size
    return chosen
def fit(out,small):
    out.mkdir();root=out.parent;src=root/'pack01'
    if not small:assert load(root/'probe01/done.json')['entry']==digest(Path(__file__))
    assert all(digest(src/k)==v for k,v in load(src/'done.json')['hashes'].items())
    data=rows(src/'pairs.jsonl')
    pool=[i for i,r in enumerate(data) if r['fold']==0]
    xx=features([s for r in data for s in [r['left'],r['right']]])
    labels=np.array([1.,-1.])
    gates={e:{} for e in [1,2,3]}
    for j,r in enumerate(data):
        if r['fold']:gates[r['fold']].setdefault(r['i'],[]).append(j)
    def assess(e,val):
        return float(np.mean([np.mean((val[v]>0)==[True,False]) for v in gates[e].values()]))
    models={};events=[];keep={}
    def update(name,idx):
        seq=(np.array(idx)[:,None]*2+np.arange(2)).ravel()
        w,info=solve(xx[seq],np.tile(labels,len(idx)))
        models[name]=w
        return (xx@w).reshape(-1,2),info
    if small:
        picks=select(pool,[],np.arange(len(data)),data,2)
        val,info=update('probe',picks)
        events.append(dict(name='probe',sel=picks,check=info))
    else:
        for seed in SEEDS:
            rnd=np.random.default_rng(seed).random(len(data))
            ref=[]
            for mode in MODES:
                sel=[];best=None;prev=np.zeros((len(data),2))
                for e in [1,2,3]:
                    if e==1:score=rnd
                    else:
                        risk=(val*labels).min(1)
                        if e==2:frozen=risk.copy()
                        score=dict(dynamic=risk,frozen=frozen,random=rnd,uncertain=np.abs(val).min(1))[mode]
                    add=select(pool,[data[j]['i'] for j in sel],score,data,24)
                    sel+=add
                    if mode=='dynamic':ref.append(add)
                    if e==1 or (mode=='frozen' and e==2):assert add==ref[e-1]
                    name=f'{mode}_{seed}_{e}'
                    val,info=update(name,sel)
                    before=assess(e,prev);after=assess(e,val)
                    if after>=before:best=name;prev=val
                    events.append(dict(name=name,add=add,sel=sel.copy(),priority=score[add].tolist(),check=info,before=before,after=after,accepted=best))
                keep[f'gate_{mode}_{seed}']=best
        # all eligible students contribute one pair, selected by a fixed hash
        seen=set();sel=[]
        for j in sorted(pool,key=lambda j:salt(1216,j)):
            if data[j]['i'] not in seen:sel.append(j);seen.add(data[j]['i'])
        v,info=update('all',sel)
        events.append(dict(name='all',sel=sel,check=info))
    write(out/'events.jsonl',events)
    np.savez_compressed(out/'heads.npz',**models)
    docs=rows(src/'dev.jsonl') if not small else rows(src/'train.jsonl')[:2]
    output=[];W=np.stack(list(models.values()),1)
    for d in docs:
        c=d['c'];lo=boundary(d);z=rules(d);f=fact(d)
        values=(features(c)@W).T
        for name,vec in zip(models,values,strict=True):z[name]=predict(vec,lo)
        for k,v in keep.items():z[k]=z[v] if v else lo
        cuts=list(set(z.values()))
        answers={str(k):apply(d,f,k) for k in sorted(cuts)}
        for k in cuts:assert answers[str(k)].split('\n',1)[1]==''.join(c[k:])
        output.append(dict(i=d['i'],q=d['q'],id=d['id'],fact=f,lo=lo,pick=z,answers=answers,original=d['text']))
    write(out/'decisions.jsonl',output)
    dump(out/'done.json',dict(entry=digest(Path(__file__)),plan=digest(root/'训练约定.md'),pack=digest(src/'done.json'),
        small=small,heads=len(events),n=len(output),hashes={f.name:digest(f) for f in out.iterdir()}))
    print(len(events),len(output),events[0]['check'],events[-1]['check'])
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ['small','full']
    fit(Path(sys.argv[1]),sys.argv[2]=='small')
