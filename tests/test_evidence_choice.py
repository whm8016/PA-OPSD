import numpy as np
import pytest

from scripts.experiments.study_cards.evidence_choice.choose import BASE, ORDER, choose
from scripts.experiments.study_cards.evidence_choice.exposure import intersection
from scripts.experiments.study_cards.evidence_choice.dispatch import feature,label
from scripts.experiments.study_cards.evidence_choice.compare import contrast
from scripts.experiments.study_cards.evidence_choice.timeline import timeline

def record(i,t,result):
    return f"[{i}]\n填空: 甲有$$6$$块糖，乙有几块？\n知识点: 应用题\n时间: 2021-06-01T08:00:0{t}\n结果: {result}"

def test_time():
    q=record(15,5,"错误")
    s=record(22,5,"正确")
    a=record(10,4,"正确")
    b=record(10,2,"错误")
    np.testing.assert_array_equal(feature(q,[a,s],[a]),feature(q,[a],[a]))
    with pytest.raises(ValueError):
        feature(q,[s],[s])
    import json
    card=json.dumps({"可引用历史":[a]},ensure_ascii=False)
    pub=[{},{"content":"当前题\n"+q+"\n学情记录\n"+card+"\n预测诊断：x"}]
    row={"sample_id":"t","messages":[{},{"content":"### INTERACTION HISTORY\n"+"\n\n".join([a,b,s]*1+[record(100+i,3,"正确") for i in range(196)])+"\n\n### CURRENT QUESTION\n"+q+"\n\n### MEMORY QUERIES\n"}]}
    case,_=timeline(row,pub,"[10][22][15][100][101,102]")
    assert case["single"]==["duplicate","same_right","prior_right"]
    assert len(case["expanded"])==5
    assert label(case)==1

@pytest.mark.parametrize("status,y", [([],0),(["duplicate"],0),(["on_right","same_right"],0),(["prior_wrong"],1),(["same_right"],1)])
def test_target(status,y):
    assert label(dict(expanded=status))==y

def test_shift():
    x={"tokens":[5,8,1],"gold":[5,7,1,2]}
    assert [intersection(x,i) for i in range(4)]==[True,True,False,False]
    x["tokens"]=[5,7]
    assert not intersection(x,2)

def test_change():
    names=[BASE,*ORDER]
    cited={a:{"17"} for a in names}
    cited[BASE]={"3"}
    cap=dict.fromkeys(names,False)
    full=dict.fromkeys(names,True)
    def pick(p=.5,correct=True):
        return choose("17",p,{"17"} if correct else set(),cited,cap,full)
    assert pick()["main"]==ORDER[0]
    assert pick(.49)["main"]==BASE and pick(.49)["no_threshold"]==ORDER[0]
    assert pick(correct=False)["main"]==BASE
    cap[ORDER[0]]=True
    full[ORDER[1]]=False
    cited[ORDER[2]].add("22")
    assert pick()["main"]==ORDER[3]
    cited[BASE].add("17")
    assert pick()["main"]==BASE

def test_missing():
    x=dict(i=1,qid="14",cap=False,score=None)
    rows=[dict(x,match=k) for k in [0,1,1]]
    assert contrast(rows,"all")[0]["limits"]==[[-4.]*3,[4.]*3]
    assert contrast(rows,"complete")==[]
