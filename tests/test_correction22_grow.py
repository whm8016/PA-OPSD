import pytest
import random
from scripts.experiments.correction22 import grow, growread as gr


def test_grow_trajectory_is_longer_than_accepted_kl_path():
    active=dict(id="a",i=7,path=[9,5],first=1)
    whole=dict(id="a",i=7,k=1,tokens=[9,5,4,2],kl_path=[9,5],accepted=True)
    grow.check_prefix(active,[9,5,4],whole,True)
    grow.check_prefix(active,[9],whole,False)
    with pytest.raises(AssertionError):grow.check_prefix(active,[9,8,4],whole,True)
    with pytest.raises(AssertionError):grow.check_prefix(active,[9,5,4],whole,False)
    with pytest.raises(AssertionError):grow.check_prefix(active,[9,5,4],dict(whole,i=1),True)
    with pytest.raises(AssertionError):grow.check_prefix(active,[9,5],dict(whole,accepted=False),True)
    with pytest.raises(AssertionError):grow.check_prefix(active,[9,5,4,2],whole,True)
    with pytest.raises(AssertionError):grow.check_prefix(active,[9],dict(whole,kl_path=[1,2]),True)


@pytest.mark.parametrize("stop",[151643,151645])
def test_grow_stopping_and_limit(stop):
    grow.validate_steps([3,4,stop],3,True)
    grow.validate_steps([3]*23+[stop],3,True)
    grow.validate_steps([3]*24,3,False)
    for bad,done in [([4,stop],True),([3,stop,4],False),([3],False),([3,stop],False),
                     ([3]*25,False),([3,-1,stop],True),([3,152064,stop],True)]:
        with pytest.raises(AssertionError):grow.validate_steps(bad,3,done)


def test_grow_rejects_changed_prompt_arm_or_token(monkeypatch):
    class Engine:
        def decode(self,z,skip_special_tokens):return "答案"
    monkeypatch.setattr(grow,"engine",lambda:Engine())
    start=dict(i=2,id="a",prefix=[5],local=True,q="7",starts={"rule":dict(prompt=[3,1],head=2)})
    row=dict(i=2,id="a",arm="rule",model="teacher",local=True,input=[3,1,5,2],first=2,
             tokens=[2,151645],end=True,pairs=[[151645,2.,9,1.]],text="答案")
    assert grow.validate_one(row,start,"rule")["stop"]
    for d in [dict(id="b"),dict(arm="mix"),dict(input=[3,1,5,4]),dict(first=3),dict(model="base"),
              dict(pairs=[[4,2.,9,1.]]),dict(pairs=[[151645,1.,9,2.]]),dict(pairs=[]),dict(text="")]:
        with pytest.raises(AssertionError):grow.validate_one(row|d,start,"rule")
    with pytest.raises(AssertionError):grow.inspect_records([start],[row])
    with pytest.raises(AssertionError):grow.inspect_records([start],[row,row])


def test_grow_shuffle_and_codes():
    texts=dict(zip(gr.KEYS,"甲乙乙乙甲甲丙"))
    values,index=gr.view_group(texts,random.Random(gr.SEED))
    assert len(values)==3 and all(values[index[k]]==texts[k] for k in texts)
    cards=[dict(values=values)]
    assert gr.parse("PEU 公式正确|数量错误|无法确认",cards,1)["marks"]=="PEU"
    for bad in ("PU 公式正确|无法确认","PQU 关系正确|条件不明|关系正确",
                "PEU 关系正确|条件不明","PEU 不对|前文有误|切断了"):
        with pytest.raises(AssertionError):gr.parse(bad,cards,1)


def test_grow_untriggered_kept_outside_semantic_count():
    def doc(i):
        return dict(i=i,q=str(i//2),answers={a:dict(mark=("P" if (i,a) in
              [(0,"rule"),(1,"rule"),(2,"neutral")] else ("U" if i else "E")),
              match=i==1,empty=False,stop=False) for a in gr.KEYS})
    items=[doc(i) for i in range(3)]
    result=gr.stats(items+[dict(i=3,q="50",answers={})],items)
    t=result["delta"]["rule-neutral"]
    assert t["conditional"]["diff"]==1/3 and t["whole"]["diff"]==1/4
    assert result["by"]["rule"]["other"]==result["by"]["rule"]["also"]==1
    assert result["by"]["neutral"]["correct"]==result["by"]["neutral"]["error"]==1
    assert result["by"]["neutral"]["hit_unknown"]==1


def test_grow_check_manifest():
    a=dict(sha={"gpu.py":"alpha","inputs.jsonl":"first"},weights=9,smoke=True)
    b=dict(sha={"gpu.py":"alpha","inputs.jsonl":"second"},weights=9,smoke=False)
    grow.comparable(b,a)
    with pytest.raises(AssertionError):grow.comparable(b|{"weights":8},a)
    with pytest.raises(AssertionError):grow.comparable(b|{"sha":{"gpu.py":"beta"}},a)
