"""Train on continuations after citations. Peers are used in the training pool only."""
import sys,re,hashlib
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import HashingVectorizer
from .fit import solve,SEEDS,features,clean,predict,rules,fact,apply
from .pack import document,rows,load,dump,write,digest,PACK,WORDS,salt,ROOT,card
SHIFT=re.compile(r'这道|现在|这里|咱们|我们|今天|这一|这次|[0-9]\.|先来|题目|接下来|看看')
def start(a):
    for j,z in enumerate(a['refs'][:3]):
        if z:return j+1
    for j,t in enumerate(a['c'][:3]):
        if WORDS.search(t):return j+1
    return 0
def stop(a,j):
    end=min(j+4,len(a['c']))
    return next((k for k in range(j,end) if SHIFT.search(a['c'][k]) and not a['refs'][k]),end)
def ids(a):
    return {v for z in a['refs'] for v in z}
def build(root,out):
    path=root/'pack01'
    assert digest(path/'train.jsonl')==load(path/'done.json')['hashes']['train.jsonl']
    tr=rows(path/'train.jsonl');orig=rows(path/'pairs.jsonl')
    valid={x['stem']:x['fold'] for x in orig}
    groups={}
    for d in tr:
        if valid.get(d['stem'])==0:groups.setdefault(d['stem'],[]).append(d)
    vec=HashingVectorizer(analyzer='char',ngram_range=(2,3),n_features=131072,alternate_sign=False,lowercase=False)
    pairs=[]
    for stem,ds in groups.items():
        if len({a['i'] for a in ds})<2:continue
        spans=[(b,k) for b in ds for k in range(len(b['c']))]
        X=vec.transform([clean(b['c'][k]) for b,k in spans])
        lookup={(b['i'],b['arm'],k):j for j,(b,k) in enumerate(spans)}
        names=[ids(z) for z in ds]
        for a in ds:
            j=start(a)
            if not j or not a['refs'][j-1]:continue
            k=stop(a,j)
            if k<=j or k==len(a['c']) or not SHIFT.search(a['c'][k]) or a['refs'][k]:continue
            ref=ids(a)
            peers=[b for b,br in zip(ds,names) if b['i']!=a['i'] and a['q']==b['q'] and br and not br&ref]
            if not peers:continue
            cand=[lookup[b['i'],b['arm'],h] for b in peers for h in range(len(b['c']))]
            loc=[lookup[a['i'],a['arm'],h] for h in range(j,k+1)]
            cos=(X[loc]@X[cand].T).toarray()
            def near(h):
                col=int(np.argmax(cos[h]))
                b,t=spans[cand[col]]
                return dict(i=b['i'],arm=b['arm'],h=t,value=float(cos[h,col]))
            neg=near(-1)
            for h in range(j,k):
                if a['refs'][h] or len(clean(a['c'][h]))<3:continue
                pos=near(h-j)
                pairs.append(dict(i=a['i'],arm=a['arm'],q=a['q'],stem=stem,left=a['c'][h],right=a['c'][k],j=h,k=k,
                                  pos=pos,neg=neg,peer=neg['value']-pos['value']))
    write(out/'pairs.jsonl',pairs)
    print('pool',len(pairs),len(set(t['stem'] for t in pairs)),len(set(t['i'] for t in pairs)),flush=True)
    return pairs
def choose(data,sel,priority):
    stems=set();students={data[j]['i'] for j in sel};chosen=[]
    for j in np.argsort(priority,kind='stable').tolist():
        t=data[j]
        if t['stem'] in stems or t['i'] in students:continue
        stems.add(t['stem']);students.add(t['i']);chosen.append(j)
        if len(chosen)==16:break
    assert len(chosen)==16
    return chosen
def train(data,out,small):
    X=features([s for r in data for s in [r['left'],r['right']]])
    peer=np.array([r['peer'] for r in data])
    events=[];models={}
    def update(name,sel):
        loc=(np.array(sel)[:,None]*2+np.arange(2)).ravel()
        w,check=solve(X[loc],np.tile([1.,-1.],len(sel)))
        models[name]=w
        events.append(dict(name=name,sel=sel.copy(),check=check))
        return ((X@w).reshape(-1,2)*np.array([1.,-1.])).min(1)
    if small:
        update('test',choose(data,[],np.arange(len(data)))[:3])
    else:
        for seed in SEEDS:
            rnd=np.random.default_rng(seed).random(len(data))
            ref=[]
            for mode in ['peer','frozen','plain','random','similarity']:
                sel=[]
                for epoch in [1,2,3]:
                    if epoch==1:priority=rnd
                    else:
                        adaptive=val-.5*peer
                        if epoch==2:fixed=adaptive.copy()
                        priority=dict(peer=adaptive,frozen=fixed,plain=val,random=rnd,similarity=-peer)[mode]
                    sel.extend(choose(data,sel,priority))
                    if mode=='peer':ref.append(sel.copy())
                    if epoch==1 or (epoch==2 and mode=='frozen'):assert sel==ref[epoch-1]
                    val=update(f'{mode}_{seed}_{epoch}',sel)
        seen=set();sel=[]
        for j in sorted(range(len(data)),key=lambda j:salt(j,1216)):
            if data[j]['i'] not in seen:seen.add(data[j]['i']);sel.append(j)
        update('all',sel)
    write(out/'events.jsonl',events)
    np.savez_compressed(out/'heads.npz',**models)
    print('fits',len(events),events[0]['check'],flush=True)
    return models
def plan(a,models,W):
    c=a['c'];j=start(a)
    z=rules(a)
    z['early']=stop(a,j) if j else 0
    z['anchor']=j
    y=(features(c)@W).T
    for k,v in zip(models,y,strict=True):z[k]=predict(v,j) if j else 0
    f=fact(a)
    if f['q']:
        now,old=card(a['public'])
        stamp=max(t['stamp'] for t in old if t['q']==f['q'])
        f['lead']=stamp[:10]+' 的 ['+f['q']+'] 题，你'+('答对了。' if f['ok'] else '没有答对。')
    answers={str(k):apply(a,f,k) if k else a['text'] for k in sorted(set(z.values()))}
    return dict(i=a['i'],id=a['id'],q=a['q'],fact=f,pick=z,answers=answers)
def run(out,small):
    root=out.parent;out.mkdir()
    if not small:assert load(root/'trprobe01/done.json')['entry']==digest(Path(__file__))
    data=build(root,out)
    models=train(data,out,small);W=np.stack(list(models.values()),1)
    path=PACK/'public.jsonl'
    assert digest(path)==load(PACK/'manifest.json')['dev']
    pub=rows(path);seen=rows(ROOT/'tutor_switch_20261216_r1/fit02/six.jsonl')
    b=[document(t,i,3) for i,t in enumerate(pub,1)]
    for t,m in zip(b,seen,strict=True):
        assert t['id']==m['id'] and hashlib.sha256(t['text'].encode()).hexdigest()==m['hash'][3]
    q=sorted(set(t['q'] for t in b),key=lambda x:salt('scope',1216,x))[:50]
    second=[min([t for t in b if t['q']==h],key=lambda t:salt(1216,t['id'])) for h in q]
    a=rows(root/'pack01/dev.jsonl')
    for key,docs in [('base',a),('sft',second)]:
        if small:docs=docs[:1]
        u=[plan(x,models,W) for x in docs]
        write(out/(key+'.jsonl'),u)
        write(out/(key+'_raw.jsonl'),docs)
    dump(out/'done.json',dict(entry=digest(Path(__file__)),design=digest(root/'迁移约定.md'),hashes={x.name:digest(x) for x in out.iterdir()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ['small','full']
    run(Path(sys.argv[1]),sys.argv[2]=='small')
