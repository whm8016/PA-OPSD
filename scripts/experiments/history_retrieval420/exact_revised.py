"""Retrieve the complete set of history events referenced by the revised SFT420 target.

Input is a public, already cut LongTutor prefix. The edited citation audit is
used for supervision and comparison only. No generator or LLM is involved.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from itertools import combinations
import json
from pathlib import Path
import traceback
import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits
from .aligned_live import validate
from .official_pool import prepare
from .live import cc, fields, NAMES
from .live_data import FOLD, PANEL, B
from .live_gpu import read, dump, rows, sha
from .cardpool import lines

ROOT=B/'exact_harness_20261222_r1/revised'
CACHE=B/'official_harness_20261222_r2/pool01'
PUBLIC=B/'live_harness_20261222_r1/pool01'
AUDIT=B/'minimal420_20261222_r1/freeze03/audit.jsonl'
ACTUAL=B/'live_harness_20261222_r1/pack02/retain/sft420.jsonl'
SLOTS=('最近正确','最相似正确','最近错误','最相似错误')
LOCAL=['slot_'+s for s in SLOTS]+['first','max_tag','max_text','max_depth','max_math',
 'max_leaf','max_detail','recent_day','recent_week','weak_tag','weak_text','weak_all',
 'wrong_weak','right_leaf','same_tree','foil','tag10','text5','masked5','tag_ratio','text_ratio']
FEATURE=NAMES+LOCAL
DIM=len(FEATURE)
FULL=['one','two']+['member_'+s for s in FEATURE]+['worst_'+s for s in FEATURE]+['pair_same_outcome','pair_same_leaf']
REG=1.0

def public_candidates(r):
    # V2 could only cite the four original public-card anchors, before edits.
    anchors=cc.make_card(r['now'],r['h'])['evidence']
    q=fields(r['now'])['qid']
    by_record={}
    for slot,s in enumerate(SLOTS):
        if s not in anchors or anchors[s]['qid']==q:
            continue
        pos=anchors[s]['pos']
        e=r['h'][pos-1]
        a=by_record.setdefault(e,dict(pos=pos,slots=[0]*4))
        a['slots'][slot]=1
    ps=[a['pos'] for a in by_record.values()]
    positions={p['pos']:i for i,p in enumerate(r['pool'])}
    if not ps:
        return ps,np.empty((0,DIM))
    x=r['x'][[positions[p] for p in ps]]
    mx=x.max(axis=0)
    features=[]
    for j,(v,entry) in enumerate(zip(x,by_record.values(),strict=True)):
        tag,lex,right,age=v[0],v[1],v[4],v[5]
        weak=(tag<.25 and not v[27] and not v[29] and lex<.1 and v[33]<.1)
        extra=entry['slots']+[j==0]+[v[c]>0 and v[c]==mx[c] for c in (0,1,26,32,27,29)]
        extra+=[age<=np.log(2),age<=np.log(8),tag<.25,lex<.05,weak,
                weak and not right,right and v[27],v[27] or v[28],
                not v[29] and not v[27] and not v[32],tag*10,lex*5,v[33]*5,
                tag/max(.01,mx[0]),lex/max(.01,mx[1])]
        features.append([*v,*extra])
    x=np.asarray(features,dtype=float)
    assert x.shape==(len(ps),DIM) and np.isfinite(x).all()
    return ps,x

def design(r):
    ps,x=public_candidates(r)
    names=[()]; values=[np.zeros(len(FULL))]
    for k in (1,2):
        for ix in combinations(range(len(ps)),k):
            if k==2 and len({fields(r['h'][ps[j]-1])['qid'] for j in ix})==1:
                continue
            z=x[list(ix)]
            pair=[0,0] if k==1 else [int(z[0,t]==z[1,t]) for t in (4,27)]
            names.append(tuple(ps[j] for j in ix))
            values.append([k==1,k==2,*z.mean(0),*(z.min(0) if k==2 else np.zeros(DIM)),*pair])
    return ps,names,np.asarray(values,dtype=float)

def train(xs,ys):
    n=len(xs)
    a=np.zeros((n,11,len(FULL)))
    bias=np.full((n,11),-np.inf)
    for i,x in enumerate(xs):
        a[i,:len(x)]=x
        bias[i,:len(x)]=0
    indices=np.arange(n)
    def loss(w):
        scores=(a@w)+bias
        cost=np.sum(logsumexp(scores,axis=1)-scores[indices,ys])+REG*(w@w)/2
        g=softmax(scores,axis=1)
        g[indices,ys]-=1.
        return cost,g.ravel()@a.reshape(-1,len(w))+REG*w
    start=np.zeros(len(FULL))
    res=minimize(loss,start,jac=True,method='L-BFGS-B',options=dict(ftol=1e-12,maxiter=1000))
    assert res.success and np.linalg.norm(res.jac)<.01
    v=np.random.default_rng(42).normal(size=len(FULL))
    v/=np.linalg.norm(v)
    w=res.x*.7
    err=abs((loss(w+1e-5*v)[0]-loss(w-1e-5*v)[0])/2e-5-loss(w)[1]@v)
    assert err<1e-5
    return dict(train=n,initial=float(loss(start)[0]),final=float(res.fun),steps=int(res.nit),
                gradient_norm=float(np.linalg.norm(res.jac)),finite_difference_error=err,
                features=FULL,weights=res.x.tolist(),reg=REG,paths=sha(PUBLIC/'paths.json'))

def predict_from_design(r,d,model):
    ps,names,x=d
    assert model['features']==FULL
    prob=softmax(x@model['weights'])
    j=int(np.argmax(prob))
    pred=list(names[j])
    return dict(id=r['id'],positions=pred,records=[r['h'][p-1] for p in pred],
                qids=[fields(r['h'][p-1])['qid'] for p in pred],set_probability=float(prob[j]),
                candidates=ps)

class Retriever:
    def __init__(self,model,paths=PUBLIC/'paths.json'):
        self.model=read(Path(model))
        if sha(Path(paths))!=self.model['paths']:
            raise ValueError('Different tree bank')
        self.paths=read(Path(paths))

    def predict(self,row):
        r=prepare(validate(row),self.paths)
        return predict_from_design(r,design(r),self.model)

def target(r,ref,d):
    required={s['record'] for s in ref['selected']}
    assert len(required)==len(ref['selected'])
    for s in ref['selected']:
        t=fields(s['record'])
        assert t['qid']==s['id'] and (t['result']=='正确')==s['correct']
        assert t['date']<fields(r['now'])['date']
        assert sum(h==s['record'] for h in r['h'])==len(s['raw_index'])
    matches=[j for j,ps in enumerate(d[1]) if {r['h'][p-1] for p in ps}==required]
    assert len(matches)==1,(ref['i'],d[1],ref['refs'])
    return matches[0]

def metrics(a,mode='positions'):
    c=Counter(); confusion=np.zeros((3,5),dtype=int)
    for t in a:
        g=set(t['gold_positions']); p=set(t[mode])
        confusion[len(g),len(p)]+=1
        c.update(n=1,exact=int(g==p),nonempty=int(bool(g)),nonempty_exact=int(bool(g) and p==g),
                 missing_only=int(p<g),extra_only=int(g<p),both=int(bool(g-p) and bool(p-g)),
                 gold=len(g),shown=len(p),hits=len(g&p),missing=len(g-p),extra=len(p-g))
    return dict(**c,confusion_gold_rows012_pred_cols01234=confusion.tolist())

def run(out):
    files=[Path(__file__),AUDIT,ACTUAL,FOLD,PANEL,CACHE/'features.joblib',PUBLIC/'paths.json',PUBLIC/'public.jsonl']
    dump(out/'config.json',dict(cpu_threads=1,gpu=0,api=0,seed=42,reg=REG,
        objective='listwise negative log probability of the exact revised event set + L2',
        labels='freeze03.selected.record in pack02/retain order, including 66 empty sets',
        inputs={str(p):sha(p) for p in files}))
    assert sha(CACHE/'features.joblib')==read(CACHE/'status.json')['pool']
    data=joblib.load(CACHE/'features.joblib')
    folds=read(FOLD)
    ids=[r['id'] for r in data]
    q=[fields(r['now'])['qid'] for r in data]
    assert ids[:420]==folds['ids'] and len(set(k.split('||')[0] for k in ids))==len(data)==560
    assert not set(q[:420])&set(q[420:])
    fit128=set(read(PANEL)['fit'])
    assert len(fit128)==128 and fit128<=set(ids[:420])
    dump(out/'manifest.json',dict(ids=ids,folds=folds['folds'],panel128=sorted(fit128)))
    edits=rows(AUDIT); actual=rows(ACTUAL)
    assert len(edits)==len(actual)==420
    assert [t['id'] for t in edits]==[t['id'] for t in actual]
    assert [t['i'] for t,s in zip(edits,actual) if t['v2']!=s['content']]==[391]
    assert not edits[390]['selected']
    labels={t['id']:t for t in edits}
    assert set(labels)==set(ids[:420])
    designs=[design(r) for r in data]
    ys=[target(r,labels[r['id']],d) for r,d in zip(data[:420],designs[:420])]
    print('labels',Counter(len(t['selected']) for t in edits),flush=True)
    def fold(k,tr,te):
        assert not set(tr)&set(te) and set(tr)<=set(range(420))
        assert not {q[i] for i in tr}&{q[i] for i in te}
        model=train([designs[i][2] for i in tr],[ys[i] for i in tr])
        dump(out/f'model{k}.json',model)
        print('model',k,len(tr),len(te),model['steps'],model['gradient_norm'],flush=True)
        return [dict(i=i+1,fold=k,**predict_from_design(data[i],designs[i],model)) for i in te]
    oof=[]
    for k,f in enumerate(folds['folds'],1):
        oof.extend(fold(k,f['fit'],f['held']))
    oof.sort(key=lambda t:t['i'])
    assert [t['id'] for t in oof]==ids[:420]
    lines(out/'train.jsonl',oof)
    dev=fold(0,list(range(420)),list(range(420,560)))
    lines(out/'dev.jsonl',dev)
    dump(out/'frozen.json',dict(train=sha(out/'train.jsonl'),dev=sha(out/'dev.jsonl'),model=sha(out/'model0.json')))
    audit=[]
    for i,t in enumerate(oof):
        key=t['id']; label=labels[key]
        ps=list(designs[i][1][ys[i]])
        records=[data[i]['h'][p-1] for p in ps]
        exact=set(records)==set(t['records'])
        assert exact==(set(ps)==set(t['positions']))
        audit.append(dict(**t,legacy_i=label['i'],current=data[i]['now'],panel=key in fit128,
                    gold_positions=ps,gold_records=records,duplicate_raw=any(len(s['raw_index'])>1 for s in label['selected']),
                    first=t['candidates'][:1],exact=exact,content=actual[label['i']-1]['content']))
    lines(out/'audit.jsonl',audit)
    summary={s:{m:metrics(a,m) for m in ('positions','first','candidates')}
        for s,a in [('oof420',audit),('oof128',[t for t in audit if t['panel']])]}
    summary.update(dev_predictions_only=len(dev),dev_card_sizes=dict(Counter(len(t['positions']) for t in dev)),
                   duplicate_raw=sum(t['duplicate_raw'] for t in audit))
    dump(out/'summary.json',summary)
    print(summary)
    return dict(ok=True,summary=sha(out/'summary.json'),gpu=0,api=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=str)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--input',type=Path)
    args=parser.parse_args()
    out=ROOT/args.run
    if Path(args.run).name!=args.run or args.run in ('','.','..'):
        raise ValueError('Pass a fresh run name')
    out.mkdir(parents=True,exist_ok=False)
    with (out/'run.log').open('x',encoding='utf8') as log,redirect_stdout(log),threadpool_limits(1):
        try:
            if args.model is None and args.input is None:
                result=run(out)
            else:
                h=Retriever(args.model)
                dump(out/'config.json',dict(model=sha(args.model),public=sha(args.input),cpu_threads=1))
                pred=[h.predict(r) for r in rows(args.input)]
                lines(out/'predictions.jsonl',pred)
                result=dict(ok=True,n=len(pred),predictions=sha(out/'predictions.jsonl'))
            dump(out/'status.json',result)
        except BaseException:
            traceback.print_exc(file=log)
            dump(out/'status.json',dict(ok=False))
            raise
