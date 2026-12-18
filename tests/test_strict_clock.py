import pytest
from scripts.experiments.study_cards.strict_clock.model import encode,prior
from scripts.experiments.study_cards.strict_clock.interval import select,views,zero_gap


def record(t,k="3",outcome="正确",tag="乙"):
    return f"[{k}]\n填空: 计算 12+3。\n知识点: 甲, {tag}\n时间: 2021-05-01T12:00:{t:02d}\n结果: {outcome}"


def test_ties_have_no_effect_even_with_outcome_change():
    cur=record(25,"9","错误")
    kept=[record(1),record(5,"4","错误")]
    assert encode(cur,kept)==encode(cur,kept+[record(25)])==encode(cur,kept+[record(25,"5","错误")])


def test_after_cutoff_not_silently_allowed():
    with pytest.raises(ValueError):
        prior(record(15),[record(16)])
    with pytest.raises(ValueError):
        prior(record(15),["undated"])


def test_deeper_topic_distinct_from_broad_statistics():
    a=encode(record(15,"9"),[record(1)])
    b=encode(record(15,"9"),[record(1,tag="丙")])
    assert a["text"]==b["text"] and a["hist"]==b["hist"] and a["core"]==b["core"]
    assert a["depth"]!=b["depth"] and len(a["depth"])==28


def test_ambiguity_requires_shared_topic_and_no_answer():
    current=record(25,"9","错误")
    past=[record(3)]
    x=views(current,past+[record(25,"7")])
    assert x==views(current,past+[record(25,"8","错误")])
    assert x[1:]==(True,True)
    assert views(current,past+[record(25).replace("甲, 乙","戊, 己")])[1:]==(True,False)
    y=zero_gap(x[0])
    assert y["hist"][:6]==x[0]["hist"][:6]
    assert y["hist"][6:8]==[0,0] and x[0]["hist"][6]>0
    assert y["hist"][8:]==x[0]["hist"][8:]


def test_only_recall_can_change():
    assert select("Recall Failure","Procedural Error",True)=="Procedural Error"
    assert select("Recall Failure","Procedural Error",False)=="Recall Failure"
    assert select("Conceptual Gap","Procedural Error",True)=="Conceptual Gap"
