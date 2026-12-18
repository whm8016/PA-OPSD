import math
import pytest
from scripts.experiments.study_cards.preserve_math.diagnosis import gate,P,T
from scripts.experiments.study_cards.preserve_math.fuse import fuse
from scripts.experiments.study_cards.preserve_math.results import pair

def row(i,y=True,year='2020'):
    return f'[{i}]\n填空: 练习\n时间: {year}-01-01T00:00:00\n结果: '+('正确' if y else '错误')

def test_decision():
    assert gate(P,P,-.2,1)==T
    assert gate(T,T,.2,-1)==P
    for args in ((P,T,-.2,1),(P,P,-math.log(2),1),(P,P,-.2,.5)):
        assert gate(*args)==P
    assert gate('Recall Failure','Recall Failure',0,2)=='Recall Failure'

def test_new_citations():
    a,b,c,d=row(1),row(2),row(3),row(4,False)
    current=row(5,year='2022')
    assert fuse(current,[a,b,c,d],[c,b],[a,b,d])==[b,a,c]
    assert fuse(current,[a,b,c,d],[c,b],[a,b,d],2)==[b,a]
    assert fuse(current,[a,b,c,d,c],[c,b],[a,b,d])==[b,a,d]
    with pytest.raises(AssertionError):
        fuse(current,[current],[current],[])

def test_cluster():
    r=[dict(q='q',number=i,a={'ok':False},b={'ok':True}) for i in range(4)]
    s=pair(r,'a','b','ok')
    assert s['questions']==1 and s['sign_p']==1 and s['ci']==[1,1]
    assert s['gains']==list(range(4)) and not s['losses']
