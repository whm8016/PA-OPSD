from scripts.experiments.tutor_separate.audit import methods,teacher_view,validate,TAGS,ARMS,S
from scripts.experiments.tutor_separate.score import grade,exact,gate
from scripts.experiments.tutor_repair.task import rows
from pathlib import Path
import pytest
def test_replay():
    from scripts.experiments.tutor_separate.audit import replay
    x=dict(i=5,tag='split',public=['a'])
    other=dict(i=5,tag='plain',public=['b'])
    replay('teacher',[x],[other,x],1)
    with pytest.raises(AssertionError):replay('teacher',[x],[other,dict(x,public=['b'])],1)
    with pytest.raises(AssertionError):replay('teacher',[x],[other,x,x],1)
def test_actual_panel():
    f=methods(S/'worker.py')
    panel=rows(Path('outputs/pa_opsd/tutor_separate_20261217_r1/probe01_in/panel.jsonl'))
    assert len(panel)==36
    for t in panel:
        i=t['i'];bank={(i,k):'笔记'+k for k in TAGS}
        for k in TAGS:validate(t,k,f['notes'](t,k))
        for k in ARMS:teacher_view(t,k,f['teacher'](t,k,bank)['public'],bank,f['RULE'])
        with pytest.raises(AssertionError):validate(t,'past_only',f['notes'](t,'past_all'))
        with pytest.raises(AssertionError):teacher_view(t,'split',f['teacher'](t,'both',bank)['public'],bank,f['RULE'])
def test_marks():
    assert grade('O+')['use'] and grade('O')['ok'] and not grade('O')['use']
    assert grade('X')['valid'] and not grade('X')['ok']
    assert not grade('XH')['valid'] and grade('MA')['math']
    with pytest.raises(AssertionError):grade('H+')
    assert exact(0,0)==1 and exact(6,0)==.03125
def test_decision():
    d={k:dict(ok=8,math=2,use=3) for k in ARMS}
    d['split']['ok']=11
    assert gate(d,3)['passed']
    for k,val in [('ok',9),('use',4),('math',1)]:
        assert not gate(dict(d,both={**d['both'],k:val}),3)['passed']
