"""Additional checks, not a new policy. Enumerate missing outcomes and conditional reallocations."""
from .common import *
import numpy as np,itertools,math
from functools import lru_cache
def value(t,a):
    x=t['values'][assign(t,a)]
    return None if x is None else x['overall_score']
def summarized_interval(s):
    return [float(np.min(s)),float(np.max(s))]
def measure(g,a,b):
    known=[];miss=0
    for t in g:
        x,y=value(t,a),value(t,b)
        if assign(t,a)==assign(t,b):known.append(0)
        elif x is None or y is None:miss+=1
        else:known.append(x-y)
    return dict(n=len(g),q=len(set(t['q'] for t in g)),valid=len(known),missing=miss,
        sum=sum(known),wins=sum(x>0 for x in known),losses=sum(x<0 for x in known),ties=known.count(0),
        evaluable_mean=sum(known)/len(known) if known else None,AH=sum(t['pair']=='AH' for t in g))
def within(z,idx,cols,seen):
    # Conditional reference distribution over all allocations with the original count of asks per problem.
    # This is not a randomized trial and does not give a causal significance test.
    by=defaultdict(list)
    for i,x in enumerate(z):by[x['q']].append(i)
    groups=[]
    for k,units in by.items():
        m=sum(z[j]['choice']['own']=='ask' for j in units)
        if 0<m<len(units):groups.append((k,units,m))
    assert len(groups)==15 and sum(len(units) for q,units,m in groups)==54
    @lru_cache(None)
    def options(d,k):
        a=Counter({(0,0):1})
        for y in d:
            b=a.copy()
            for (i,s),v in a.items():
                if i<k:b[(i+1,s+y)]+=v
            a=b
        count={total:p for (i,total),p in a.items() if i==k}
        assert sum(count.values())==math.comb(len(d),k)
        return count
    cache={};rows_out=[]
    for case in idx:
        d=cols['ask'][case]-cols['hint'][case]
        enc=tuple(int(d[i]) for q,u,k in groups for i in u)
        if enc in cache:continue
        obs=0;expected=0.;dist=Counter({0:1});n=0;allocations=1
        for q,units,k in groups:
            ds=tuple(int(d[i]) for i in units)
            obs+=sum(int(d[i]) for i in units if z[i]['choice']['own']=='ask')
            n+=len(units);expected+=k*sum(ds)/len(units);allocations*=math.comb(len(units),k)
            r=options(ds,k)
            external=Counter()
            for x,p in dist.items():
                for y,b in r.items():external[x+y]+=p*b
            dist=external
        assert sum(dist.values())==allocations
        assert abs(sum(x*p for x,p in dist.items())/allocations-expected)<1.e-10
        prob=sum(p for x,p in dist.items() if x>=obs)/allocations
        cache[enc]=dict(completion=case,mean=(obs-expected)/n,at_least_as_good=prob,n=n,allocations=allocations)
    vals=list(cache.values());r=summarized_interval([x['mean'] for x in vals])
    assert np.allclose([seen['lower'],seen['upper']],r)
    return dict(n=54,nq=15,allocations=vals[0]['allocations'],unique_completions=len(vals),delta=r,
      at_least_as_good=summarized_interval([x['at_least_as_good'] for x in vals]),cases=vals)
def case_stats(data,history,refs):
    table=[]
    bad={x['slot'] for x in refs if x['code']=='D'}
    for t,p in zip(data,history,strict=True):
        assert t['u']==p['u'] and t['q']==p['q'] and t['choice']==p['choice']
        for a in ARMS:
            d=p[a];assert d['slot']==t['slots'][a]
            label=d['label']
            c=d['claims']
            table.append(dict(u=t['u'],q=t['q'],arm=a,chosen=assign(t,'own')==a,slot=d['slot'],score=value(t,a),
               math=label['math'],action=label['action'],personal_inference=label['trace'],answer=label['leak'],
               cut=not d['terminator'],old_math_conflict=d['slot'] in bad,
               absent=any(x['scope']=='absent' for x in c),status_conflict=any(x.get('visible')=='conflict' for x in c),
               cited=any(x['scope']=='card' for x in c)))
    assert len(table)==len({x['slot'] for x in table})==420
    def metrics(g):
        scored=[x['score'] for x in g if x['score'] is not None]
        return dict(n=len(g),valid=len(scored),mean=sum(scored)/len(scored) if scored else None,
          high_4_5=sum(x>=4 for x in scored),low_1_2=sum(x<=2 for x in scored),
          old_math=sum(x['old_math_conflict'] for x in g),math_E=sum(x['math']=='E' for x in g),
          multirisk=sum(x['old_math_conflict'] or x['absent'] or x['status_conflict'] for x in g),
          only_description=sum(x['old_math_conflict'] and not x['absent'] and not x['status_conflict'] for x in g))
    report={}
    for a in ARMS+['own','pooled']:
        g=[t for t in table if (a=='pooled' or t['arm']==a or a=='own' and t['chosen'])]
        stats=dict(all=metrics(g))
        for k in ['M','E','Z','U']:stats[k]=metrics([t for t in g if t['math']==k])
        for k in ['old_math_conflict','absent','status_conflict','personal_inference','cut','cited']:
            stats[k]=metrics([t for t in g if t[k]])
        report[a]=stats
    return table,report
def run(out,paired,history,refs):
    data=rows(pin(paired,'samples.jsonl'));assert len(data)==140
    tab,rep=case_stats(data,rows(pin(history,'samples.jsonl')),rows(pin(refs,'samples.jsonl')))
    dump(out/'risk_by_slot.jsonl',tab);write(out/'risk.json',rep)
    missing=[(z['u'],a,z['slots'][a]) for z in data for a in ARMS if value(z,a) is None]
    assert len(missing)<=6
    completions=list(itertools.product(range(1,6),repeat=len(missing)))
    assert len(completions)==5**len(missing)
    lookup={sid:i for i,(_,_,sid) in enumerate(missing)}
    cols={a:np.array([[c[lookup[t['slots'][assign(t,a)]]] if value(t,a) is None else value(t,a) for t in data] for c in completions]) for a in ALL}
    assert all(np.all((v>=1)&(v<=5)) for v in cols.values())
    for i,t in enumerate(data):
        assert all(('ask' if t['score'][a]>=.75 else 'hint')==t['choice'][a] for a in RULES)
    dump(out/'samples.jsonl',[dict(**{k:t[k] for k in ('u','q','slots','strict','score','choice','pair')},
          overall={a:value(t,a) for a in ALL}) for t in data])
    subset=groups(data)
    checks=0;summary={}
    def report(g):
        ix=[i for i,t in enumerate(data) if t in g]
        if not ix:return dict(n=0)
        oracle=np.maximum(cols['ask'],cols['hint'])[:,ix].mean(1)
        items={a:cols[a][:,ix].mean(1) for a in ALL}
        best_fixed=np.maximum(items['ask'],items['hint'])
        return dict(n=len(g),q=len(set(t['q'] for t in g)),AH=sum(t['pair']=='AH' for t in g),
          changes={a:sum(t['choice'][a]!=t['choice']['own'] for t in g) for a in ('total','other')},
          nonzero={a:sum(abs(t['score'][a]-t['score']['own'])>1e-12 for t in g) for a in ('total','other')},
          diff={a:summarized_interval(items['own']-items[a]) for a in ARMS+['total','other']},
          own_minus_better_fixed=summarized_interval(items['own']-best_fixed),
          score_peeking_upper=summarized_interval(oracle),oracle_minus_fixed=summarized_interval(oracle-best_fixed),
          oracle_minus_own=summarized_interval(oracle-items['own']))
    for name,g in subset.items():
        mask=[i for i,t in enumerate(data) if t in g]
        z=load(pin(paired,name+'.json'))
        for a,stat in z['arms'].items():
            assert sum(value(x,a) is not None for x in g)==stat['valid']
            s=stat['stats']['overall_score']
            assert np.allclose([s['lower'],s['upper']],summarized_interval(cols[a][:,mask].mean(1)))
            checks+=1
        for key,e in z['deltas'].items():
            a,b=key.split('-');s=e['stats']['overall_score']
            bounds=summarized_interval((cols[a][:,mask]-cols[b][:,mask]).mean(1))
            assert np.allclose([s['lower'],s['upper']],bounds)
            checks+=1
        summary[name]=report(g)
    for base in ('total','other'):
        g=subset['switch_'+base];by={}
        for key in ('ask','hint','AH','not_AH'):
            sub=[t for t in g if (t['choice']['own']==key or (key=='AH' and t['pair']=='AH') or (key=='not_AH' and t['pair']!='AH'))]
            by[key]=dict(**measure(sub,'own',base),details=report(sub))
        assert by['ask']['sum']+by['hint']['sum']==by['AH']['sum']+by['not_AH']['sum']
        summary[base+'_by_direction']=by
    for k in ('ask','hint'):
        g=[x for x in data if x['choice']['own']==k]
        summary['own_selected_'+k]=dict(**measure(g,'ask','hint'),details=report(g))
    buckets=Counter((x['choice']['own'],x['choice']['total'],x['choice']['other']) for x in data)
    summary['patterns']={'_'.join(k):v for k,v in buckets.items()}
    summary['no_support']=sum(not t['support'] for t in data)
    summary['no_donor']=sum(t['donor'] is None for t in data)
    summary['joint_switch']=sum(all(assign(x,a)!=assign(x,'own') for a in ('total','other')) for x in data)
    write(out/'mechanism.json',summary)
    exp=within(data,range(len(completions)),cols,load(pin(paired,'within_question.json'))['stats']['overall_score'])
    write(out/'allocation.json',exp)
    write(out/'verified.json',dict(inputs=[paired,history,refs],n=140,missing=missing,checks=checks,api=0,completions=len(completions)))
    print('matched primary checks',checks,'enumeration',len(completions),'allocations',exp['allocations'],exp['delta'])
