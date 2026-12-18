"""Out-of-panel replication of a conservative retrieval check. Refit tag evidence with all visible clusters omitted."""
from collections import Counter
from functools import lru_cache
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from .panel import h,example,assign,KINDS
from .retrieval import choices,score_choice,rank_keys,paired
from .rerank import select,verify_choice
from .separate import rule
from .io import sha,read,rows,use,lines,write
from .stream import full_data
from . import SEED,ROOT,DIR

def provider(qset,it):
    @lru_cache(None)
    def fit(omit):
        train=[q for q,v in qset.items() if v['cluster'] not in omit]
        labels=[str(KINDS[qset[q]['operation']]) for q in train]
        assert set(labels)==set('123')
        doc=lambda q:' '.join(it[q]['tags'])+' '
        clf=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True),
                   LogisticRegression(C=8.,max_iter=500,random_state=SEED))
        clf.fit([doc(q) for q in train],labels)
        assert np.max(clf[-1].n_iter_)<500
        return train,clf
    return fit

def estimate(bank,it,fit,visible):
    dropped=tuple(sorted({bank[q]['cluster'] for q in visible}))
    train,model=fit(dropped)
    assert not set(visible)&set(train)
    assert not set(dropped)&{bank[k]['cluster'] for k in train}
    # Preserve the original, fixed fallback used by rule() in the first probe.
    pred=model.predict([' '.join(it[q]['tags'])+' ' for q in visible])
    return {q:{'tags':str(v),'rule':rule(bank[q]['body']).replace('?','3'),
               'oracle':str(KINDS[bank[q]['operation']]),'text':'','joint':'','qwen':''}
            for q,v in zip(visible,pred,strict=True)},train

def test_case(x,seq,y,it,bank,fit,selected,lookup,ref):
    q=x['q'];i=x['i'];u=x['u'];rev=h('order'+str(i))%2
    g,pairs=choices(q,seq,bank,it,x['t'])
    visible=[q]+[e['q'] for e in g]
    system,train=estimate(bank,it,fit,visible)
    assert all(system[k]['rule']==lookup[k]['rule'] for k in visible)
    schemes=dict(original=pairs[0],
        variety=max(pairs,key=lambda pair:rank_keys('variety',pair,q,system,y,it)),
        general=max(pairs,key=lambda pair:rank_keys('rule.two',pair,q,system,y,it)),
        rule=select(pairs,q,['rule'],system,y),
        dual=select(pairs,q,['rule','tags'],system,y))
    schemes['retain']=pairs[0] if verify_choice(pairs[0],q,['rule'],system,y) else schemes['dual']
    result={};info={}
    for a,pair in schemes.items():
        v,z=score_choice('rule',q,pair,system,y,rev)
        v['outputs']={k:v['outputs'][k] for k in ('rule','tags','oracle')}
        result[a]=dict(z,replaced=int(x['old']!=v['ids']));info[a]=v
    assert x['old']==info['original']['ids']
    assert result['retain']['used']>=result['original']['used']
    if selected:assert ref[i]['code']==info['original']['outputs']['oracle']
    return dict(u=u,i=i,q=q,qs=[q]+info['original']['qs'],cluster=x['cluster'],current=x['current'],part=assign(u),
        primary=selected,training=train,candidates=visible[1:],
        fallback=any(rule(bank[k]['body'])=='?' for k in visible),scores=result,choices=info)

def summarize(z,clusters,do_test):
    counts={k:{m:sum(e['scores'][k][m] for e in z) for m in v} for k,v in z[0]['scores'].items()}
    result=dict(counts=counts,n=len(z),people=len(set(x['u'] for x in z)),nq=len(set(x['cluster'] for x in z)))
    if not do_test:return result
    pairs=[('dual',k) for k in ['original','rule','variety','general']]+[('retain','original'),('general','original'),('rule','original')]
    effects={}
    for metric in ['used','wrong','right','both','recall']:
        stats=paired(z,pairs,clusters,metric)
        for a,b in pairs:
            sets=[];diff=[]
            for e in z:
                sets.append({clusters[q] for q in e['qs']+e['choices'][a]['qs']+e['choices'][b]['qs']})
                diff.append(e['scores'][a][metric]-e['scores'][b][metric])
            vals=[]
            for c in set.union(*sets):
                v=[r for r,g in zip(diff,sets) if c not in g]
                if v:vals.append(sum(v)/len(v))
            stats[a+'-'+b]['leave_any']=[min(vals),max(vals)]
        effects[metric]=stats
    result['paired']=effects
    return result

def run(out,mode,source,single,prior=None):
    config=dict(plan=sha(ROOT/'换人换题复核约定.md'),code=sha(DIR/'replicate_retrieval.py'),
        old=[sha(DIR/(f+'.py')) for f in ('retrieval','rerank','panel','separate')],
        panel=sha(use(source,'samples.jsonl')),single=sha(use(single,'mapping.json')),api=0)
    write(out/'settings.json',config)
    panel={x['i']:x for x in rows(use(source,'samples.jsonl')) if x['u']<=420}
    assert len(panel)==491
    lookup=read(use(single,'mapping.json'))
    original={r['q']:r for r in rows(use(source,'math.jsonl')) if not r['held']}
    # choices() uses held as a membership flag. Reuse the very same candidate filter on the complementary bank.
    bank={k:dict(x,held=True) for k,x in original.items()}
    assert len(bank)==101
    ev,y,people,it,_=full_data()
    assert max(v['u'] for v in ev)==420
    fn=provider(bank,it)
    if mode=='smoke':people=people[:14]
    else:assert mode=='full' and config==read(use(prior,'settings.json'))
    outputs=[]
    for p in people:
        u=p['u'];seq=ev[(u-1)*199:u*199]
        for j in range(-1,len(seq)):
            if j>=0 and y[seq[j]['i']]:continue
            found=example(seq,p,j,it,original)
            if isinstance(found,str):continue
            outputs.append(test_case(found,seq,y,it,bank,fn,found['i'] in panel,lookup,panel))
        if u%100==0:print(u,len(outputs),flush=True)
    assert outputs
    lines(out/'samples.jsonl',outputs)
    if mode=='smoke':print('verified',len(outputs));return
    primary=[e for e in outputs if e['primary']]
    assert {e['i'] for e in primary}==set(panel) and len(outputs)==908
    clusters={k:x['cluster'] for k,x in bank.items()}
    views={'primary':primary,'all':outputs,'no_fallback':[r for r in primary if not r['fallback']],
           'original':[r for r in primary if r['current']],'history':[r for r in primary if not r['current']]}
    for k in set(e['part'] for e in primary):views[k]=[r for r in primary if r['part']==k]
    for name,z in views.items():
        if z:
            obj=summarize(z,clusters,name in ('primary','all'))
            write(out/(name+'.json'),obj)
            print(name,len(z),[(k,t['replaced'],t['used'],t['wrong'],t['right']) for k,t in obj['counts'].items()])
    write(out/'checks.json',dict(total=len(outputs),selected=len(primary),cache=list(fn.cache_info()),seed=SEED,
        min_train=min(len(e['training']) for e in outputs),max_train=max(len(e['training']) for e in outputs),api=0))
