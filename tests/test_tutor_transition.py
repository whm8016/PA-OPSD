import pytest
from scripts.experiments.tutor_transition.evaluate import decision,panel,source,exposed,elements,hits,facts,checkplan,unpack,catalogue,json,jobs,Counter
def test_input():
    cases=source();p=panel()
    assert len(cases)==11 and len(p)==24
    ex=exposed([e for c in cases for e in c['source']])
    assert all(not hits(e,ex) for t in p for e in elements(t))
    assert {c['i'] for c in cases}.isdisjoint({t['i'] for t in p})
    assert len({facts(t)[0] for t in p})==24
def test_same_information():
    a,b,c=[json.loads(x['messages'][1]['content'])['案例'] for x in jobs()]
    for x,y,z in zip(a,b,c,strict=True):
        assert x['记录']==y['记录']==z['记录']
        assert x['原稿'][0]==z['原稿'][0]
        def key(t):return Counter((m['text'],m['code'],m['review']) for m in t['原稿'])
        assert key(y)==key(z)
def test_anchor():
    for t in panel():
        es=elements(t)
        j=dict(messages=[{},dict(content=json.dumps(dict(当前题=es[0],历史=es[1:],**catalogue(t))))])
        a=dict(a=1,b=1,bridge='只用于测试',next='试验下一步')
        x=unpack(a,j)
        assert x['old'] in facts(t)[1]|facts(t)[2]
        with pytest.raises(AssertionError):unpack(dict(a,a=0),j)
        with pytest.raises(AssertionError):unpack(dict(a,b=True),j)
        with pytest.raises(AssertionError):checkplan(dict(x,past='杜撰旧题条件'),j)
def test_gate():
    groups={k:dict(ok=10,target=4,math=3,history=2,unclear=0,assume=2,direct=0) for k in ['hot','plan','cold','plain']}
    groups['hot']['target']=7
    assert decision(groups)['pass_gate']
    for f,v in [('math',4),('history',3),('target',6),('assume',3),('unclear',3),('direct',1),('ok',9)]:
        assert not decision(dict(groups,hot=dict(groups['hot'],**{f:v})))['pass_gate']
