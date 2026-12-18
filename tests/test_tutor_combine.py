from scripts.experiments.tutor_combine.study import (
    cohort,stem,effects,gate,PHASES,facts,elements,date,select_old,q,views,Path,encode,TOK,Tokenizer,
    paired,holm
)
from scripts.experiments.tutor_combine.curve import reference
from scripts.experiments.tutor_combine.trend import summarize,ORDER,TESTS,DIMS
from scripts.experiments.tutor_repair.task import rows

B=Path('outputs/pa_opsd/tutor_combine_20261217_r1')

def test_fixed_cohort():
    ts=cohort()
    assert len(ts)==30 and len({stem(t) for t in ts})==21 and len({facts(t)[0] for t in ts})==22
    for t in ts:
        assert date(select_old(t))<date(elements(t)[0])
        assert q(select_old(t)) in facts(t)[1]|facts(t)[2]

def test_public_prompt():
    ts=cohort();tails,fail=views(B,'step01')
    assert not fail
    tok=Tokenizer.from_file(str(TOK))
    for t in ts:
        x=tails[t['i']]
        for k in ('base','skill'):assert x['record_'+k]==x['record']+x[k]
        for k in PHASES:
            extra=encode(t,x[k],tok)
            assert extra['public'][1:]==t['public'][1:]
            if k=='plain':assert t['prompt']==extra['prompt']

def test_interaction_and_gate():
    ds={k:0 for k in PHASES};ds['record_skill']=1
    assert effects(ds)['interaction']==1 and effects(ds)['extra']==1
    ds.update(record=1,skill=1)
    assert effects(ds)['interaction']==-1
    tab={k:dict(n=30,unclear=2,ok=5,assume=2,math=1,direct=0,target=1) for k in PHASES}
    t=tab['record_skill'];t['target']=4
    assert gate(tab)['passed']
    for key,bad in [('ok',4),('assume',3),('direct',1),('math',2),('target',3),('unclear',3)]:
        old=t[key];t[key]=bad
        assert not gate(tab)['passed']
        t[key]=old
    assert paired([('x',1),('x',-1),('y',1)])['p']==1
    assert holm(dict(x=.03,y=.05))==dict(x=.06,y=.06)

def test_gap_change_and_missing():
    dev,versions,expected=reference();panel=rows(dev)[:1];i=panel[0]['i']
    assert set(versions)==set(expected)=={'live1','live2','fixed2'}
    data={(i,k):dict(n=125,key=k,score={u:v for u in DIMS+['avg','overall_score']}) for k,v in zip(ORDER,[3,4,4,3,3,1])}
    x=summarize(data,panel)['tests']
    assert x['gap_change']['paired']['gain']==1 and x['last']['paired']['gain']==-1
    data[i,'live2']['score']=None
    z=summarize(data,panel)
    assert z['table']['live2']['missing']==1 and z['tests']['at2']['bounds']==[-2,2]
    assert z['tests']['at2']['paired'] is None
