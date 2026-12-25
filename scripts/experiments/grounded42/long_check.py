"""Independent event filtering and cosine replay; sensitivity to label definition."""
from . import R,SRC,rows,read,sha,lines,dump,card,qid
from .retrieve import METHODS,COMPARISONS,PLAN,features
from .compare import contrast
from collections import Counter,defaultdict
from math import sqrt,log
from statistics import median
from itertools import groupby
import sys,numpy as np

def grams(t):
    return Counter(t[j:j+n] for n in (2,3,4) for j in range(len(t)-n+1))

def scores(txt):
    vec=[grams(x) for x in txt]
    df=Counter(t for v in vec for t in v)
    sq={k:(1+log((1+len(vec))/(1+v)))**2 for k,v in df.items()}
    def dot(a,b):return sum(u*b[k]*sq[k] for k,u in a.items())
    a=vec[0];na=sqrt(dot(a,a))
    for v in vec[1:]:
        den=na*sqrt(dot(v,v))
        yield dot(v,a)/den if den else 0.

def check_one(x,p,c,t):
    from ..education21.records import fields
    cur=p['cur'];old=p['h']
    assert x['i']==c['i']==p['u']+1 and x['q']==c['q']==cur['q']==qid(t)
    assert p['sample_id']==t['id']
    wanted=[h for h in old if h['t']<cur['t'] and h['cluster']!=cur['cluster'] and h['q']!=cur['q']]
    assert len(wanted)==x['eligible'] and len(old)==x['raw']==sum(h['t']<cur['t'] for h in old)
    return cur,wanted,{(v['qid'],v['date'].isoformat(timespec='microseconds'),v['result']=='正确'):j
        for j,v in enumerate(map(fields,card(t)['可引用历史']),1)}

def rank(pool,name):
    visits=[t for t in pool if (not name.endswith('_card') and name!='first') or t['visible'] is not None]
    if name.startswith('right'):visits=[t for t in visits if t['ok']]
    if name=='guarded':visits=[t for t in visits if t['admit']]
    if not visits:return None
    if name=='first':return sorted(visits,key=lambda t:t['visible'])[0]
    metric='lex' if name.startswith('text') else 'semantic'
    v=max(t[metric] for t in visits)
    tied=[t for t in visits if t[metric]==v]
    newest=max(t['time'] for t in tied)
    return min([t for t in tied if t['time']==newest],key=lambda x:int(x['old']))

def verify(source,subdir):
    from ..education21 import records as rec
    dest=R/subdir;dest.mkdir()
    src=R/source
    setup=read(src/'setup.json');lock=read(src/'lock.json');main=read(src/'summary.json')
    assert all(sha(src/f)==k for f,k in {**setup['hashes'],**lock['notes']}.items())
    assert lock['setup']==sha(src/'setup.json') and main['lock']==sha(src/'lock.json')
    assert sha(src/'judged.jsonl')==main['source'] and sha(SRC/'retrieve.py')==setup['program'] and setup['rules']==sha(PLAN)
    chosen=rows(src/'choices.jsonl');judged=rows(src/'judged.jsonl');ms=rows(src/'masked.jsonl')
    by={i:list(g) for i,g in groupby(rows(src/'pool.jsonl'),lambda v:v['i'])}
    p=rec.inputs()
    pub=rows(R/'targets/clean.jsonl')
    assert sha(R/'targets/clean.jsonl')==setup['panel']
    visible_diff=[];errors=[];repeated=Counter();eq=Counter();tok={}
    matches=defaultdict(set);stamps=defaultdict(set)
    doc=[];counts=Counter();looks=defaultdict(set)
    for x,z,t,u in zip(chosen,p,pub,judged,strict=True):
        cur,expected,h=check_one(x,z,u,t)
        i=x['i'];old=by[i]
        if len(h)!=x['card_after']:visible_diff.append([i,len(h),x['card_after']])
        surfaces=[features(v)['raw'] for v in [cur,*expected]]
        for raw,o,calc in zip(expected,old,scores(surfaces),strict=True):
            errors.append(abs(calc-o['lex']))
            assert (raw['u']+1,raw['q'],raw['t'],raw['j'],raw['y'])==(i,o['old'],o['time'],o['j'],o['ok'])
            ident=(o['old'],o['time'],o['ok'])
            assert o['visible']==h.get(ident)
            matches[i,o['old']].add(o['ok']);stamps[i,o['old'],o['time']].add(o['ok'])
            looks[i,o['old']].add((o['time'],o['ok']))
        for method in METHODS:
            pick=rank(old,method)
            assert x['picks'][method]==pick
            y=u['methods'][method]
            if not pick:
                assert not y
                continue
            counts[method]+=1
            assert all(y[k]==v for k,v in pick.items())
            assert len(stamps[i,pick['old'],pick['time']])==1
            if len(matches[i,pick['old']])>1:repeated[method]+=1
            if any(d>pick['time'] and result!=pick['ok'] for d,result in looks[i,pick['old']]):eq[method]+=1
            tt=ms[y['rank']-1]
            doc.append(dict(i=i,method=method,q=x['q'],old=y['old'],oncard=bool(y['visible']),correct=y['ok'],mark=y['mark'],
                    time=y['time'],current=tt['now'],previous=tt['old'],reason=y['why'],position=y['j']))
    assert max(errors)<1e-10 and len(errors)==25326 and len(doc)==setup['n_selected']
    assert len(by)==128 and len(ms)==main['pairs']
    records=dict()
    for method in METHODS:
        assert main['groups'][method]['selected']==counts[method]
        keys=[(o['methods'][method] or {}).get('mark','-') for o in judged]
        assert Counter(keys)==main['groups'][method]['counts']
        records[method]=np.asarray(keys)
    scoreset={}
    q=[z['q'] for z in judged]
    for a,b in COMPARISONS:
        name=a+'-'+b
        contrasts={}
        for mode,valid in [('primary',['2']),('broad',['2','1']),('unknown_positive',['2','?'])]:
            v,w=(np.isin(records[k],valid).astype(float) for k in (a,b))
            contrasts[mode]=contrast(v,w,q)
            if mode=='primary':
                assert all(contrasts[mode][key]==val for key,val in main['paired'][name].items() if key in contrasts[mode])
                deltas=np.asarray(v-w)
                chosen_q=np.asarray(q)
                contrasts[mode].update(equal_q=float(np.mean([deltas[chosen_q==qid].mean() for qid in sorted(set(q))])),
                           gains_q=len(set(chosen_q[v>w])),loss_q=len(set(chosen_q[v<w])))
        scoreset[name]=contrasts
    lines(dest/'inspected.jsonl',doc)
    result=dict(source=sha(src/'summary.json'),program=sha(SRC/'long_check.py'),positions=len(errors),
            max_cosine_error=max(errors),wrong_at_other_time=dict(repeated),overruled_later=dict(eq),
            inconsistent_timestamp=sum(len(v)>1 for v in stamps.values()),inconsistent_selected=0,
            repeated_students_qids=sum(len(v)>1 for v in matches.values()),n_distinct=len(matches),
            visible_diff=visible_diff,selected=counts,comparisons=scoreset,inspected=sha(dest/'inspected.jsonl'))
    dump(dest/'verified.json',result)
    print(len(errors),max(errors),visible_diff,dict(repeated),dict(eq))
if __name__=='__main__':
    assert all(v.isalnum() for v in sys.argv[1:])
    verify(*sys.argv[1:])
