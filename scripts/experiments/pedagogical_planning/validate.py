"""Local adversarial tests on real longitudinal events and single-variable controls."""
from .common import *
from .cohort import cohort,PRE
from .binding import *
from .events import sources
from collections import Counter
import itertools,copy
def rejected(f,expected):
    try:f()
    except expected:return True
    raise AssertionError('not rejected')
def verify(t):
    original=messages(t,'own');req=request_id(t,'own')
    assert key(t)==(t['sample_id'],t['q'],t['t'])
    assert t['sample_id'] not in str(original) and not re.search(r'参考答案|正确解法|真实诊断|供者',str(original))
    assert all(messages(t,c)[1]['content'].replace(state(t,c),'@@',1)==original[1]['content'].replace(state(t,'own'),'@@',1)
                for c in ('total','other','high','low'))
    pairs=candidates(t,'own');rev=candidates(t,'reverse');alias=candidates(t,'alias')
    assert pairs[::-1]==rev and [z[1] for z in pairs]==[z[1] for z in alias] and not candidates(t,'none')
    assert decision(t,'own','AOXNS',req)['status']=='declined'
    assert decision(t,'own','UOXNS',req)['status']=='declined'
    assert decision(t,'own','AOXPS',req)['status']=='inconsistent'
    assert decision(t,'own','AQ0123',req)['status']=='invalid_syntax'
    assert decision(t,'none','AOKPS',request_id(t,'none'))['status']=='missing'
    rejected(lambda:decision(t,'alias','AOXNS',req),ValueError)
    rejected(lambda:messages(dict(t,u=t['u']+1),'own'),ValueError)
    rejected(lambda:messages(dict(t,t='2000-01-01T00:00:00'),'own'),KeyError)
    rejected(lambda:messages(dict(t,q='000000000000'),'own'),KeyError)
    _,past=fetch(*key(t))
    checks=[];fact_count=0
    for i,(code,c) in enumerate(pairs):
        e=c['event'];good='P' if e['y'] else 'R';bad='R' if e['y'] else 'P'
        def answer(a,k,z):return decision(t,a,'HL'+k+z+'F',request_id(t,a))
        m=answer('own',code,good)
        assert m['status']=='accepted' and m['event']==e and str(e['q']) in m['fact']
        assert str(e['t']).replace('T',' ') in m['fact'] and ('答对' in m['fact'])==bool(e['y'])
        assert answer('reverse',code,good)==answer('alias',alias[i][0],good)==m
        assert answer('own',code,bad)['status']=='conflict' and answer('own',code,bad)['fact']==''
        assert answer('own',code,'B')['status']=='accepted'
        assert answer('own',code,'N')['status']=='inconsistent'
        assert answer('none',code,good)['status']=='missing'
        fact_count+=1
        # No modification to any data file or cached event. Vary transmitted keys in copies.
        for field,value in [('u',0),('i',-1),('i',False),('pos',-1),('q',t['q']),('t',t['t']),
                      ('t','2999-01-01T00:00:00'),('y',1-e['y']),('y',bool(e['y'])),('cluster','no')]:
            corrupt=dict(c,event=dict(e,**{field:value}))
            assert not bindable(t,corrupt)
            imp=copy.deepcopy(t);imp['candidates'][i]=corrupt
            if imp['candidates']==t['candidates']:
                # Python bool compares equal to 0 or 1; trusted reconstruction discards it.
                assert type(dict(candidates(imp,'own'))[code]['event'][field]) is type(e[field])
            else:rejected(lambda:messages(imp,'own'),ValueError)
            checks.append(field)
    # Same or later chronological events cannot enter an earlier lookup.
    idx,history=sources()
    excluded=[e for e in history[199*(t['u']-1):199*t['u']] if e['t']>=t['t']]
    assert len(excluded)+len(past)==199 and all(not verify_event(t,canonical(e)) for e in excluded)
    assert not verify_event(t,canonical(history[(t['u']%700)*199]))
    other=next(v for v in idx.values() if v['u']!=t['u'])
    assert not verify_event(other,canonical(past[0]))
    assert fence('你答对了[123]。',True)=='historical_or_personal'
    assert fence('先看看数量变了多少？',True)=='keep'
    assert fence('先看看数量变了多少？',False)=='truncated'
    # Determinism under tampering with the outcomes of unavailable observations, in memory only.
    current=[e['i'] for e in excluded]
    try:
        for j in current:history[j]['y']^=1
        assert messages(t,'own')==original and req==request_id(t,'own')
        from .cohort import recalc
        assert recalc(t)[1]['own']==t['score']['own']
    finally:
        for j in current:history[j]['y']^=1
    return dict(u=t['u'],q=t['q'],facts=fact_count,mutation=len(checks),excluded=len(excluded),
           identity=True,unchanged=True,request=req,nocard=True,arms=len(NAMES))
def run(out,roster):
    meta=load(pin(roster,root=NEW));assert meta['plan']==sha(PRE)
    data=rows(pin(roster,'samples.jsonl',NEW));assert data==cohort()
    items=rows(pin(roster,'items.jsonl',NEW))
    declared=set().union(*CHECKED.values())
    assert {t['q'] for t in items}==declared and all(valid_static(q) for q in declared)
    assert all(t['q'] in CHECKED[t['family']] for t in items)
    assert all(a['split']=='train' for a in data[:6]) and all(a['split']=='dev' for a in data[6:])
    checks=[verify(t) for t in data]
    dump(out/'samples.jsonl',checks)
    for t in data:
        alt=next(a for a in data if a['u']!=t['u'])
        rejected(lambda:decision(t,'own','AOXNS',request_id(alt,'own')),ValueError)
    z=dict(n=len(data),items=len(items),bound=sum(t['facts'] for t in checks),
           tamper=sum(t['mutation'] for t in checks),unavailable=sum(t['excluded'] for t in checks),
           cross_person=len(data),support=Counter(x['family'] for x in items),
           api=0,updates=0,roster=roster,gate=sha(HERE/'binding.py'),source=sha(HERE/'cohort.py'),plan=sha(PRE))
    write(out/'verified.json',z);print(z)
