import pytest,torch
from scripts.experiments.correction22 import R,P,read,rows
from scripts.experiments.correction22.live_math import PAIR,SKIP,choose,controls
from scripts.experiments.correction22.replay_math import support,aggregate
from scripts.experiments.correction22.panel import with_note
from scripts.experiments.expert21 import prompt

def test_indices():
    assert not set(PAIR)&set(SKIP)
    assert all(x!=y and note for x,y,note in PAIR.values())
    assert len(controls())>=29

def test_logit_difference():
    z=torch.zeros(152064)
    z[19]=0.25
    z[17]=1
    assert support({"old":19,"new":17},z)["margin"]==.75
    with pytest.raises(AssertionError):support({"old":19,"new":19},z)
    with pytest.raises(AssertionError):support({"old":0,"new":1},z[:3])

def test_coherent_example():
    raw=R/"kl_fit02/live/27"
    if not (raw/"reviews.json").is_file():pytest.skip("no online artifacts")
    t=read(raw/"tasks.json")[1]
    e=read(raw/"reviews.json")[1]["outcome"]["edit"]
    teacher=rows(P/"fit.jsonl")[105]["teacher"]
    z=choose(105,t,e,teacher)
    a,b=z["data"]["splice"],z["data"]["local"]
    assert (a["k"],a["before"],a["after"])==(79,"这","请")
    assert (b["k"],b["before"],b["after"])==(84,"4","2")
    assert b["retained"].endswith("相差了1")
    assert z["why"]!=z["control"] and z["why"]==e["why"]
    assert len(prompt(with_note(teacher,z["control"])))==len(prompt(with_note(teacher,z["why"])))
    assert teacher!=with_note(teacher,z["control"])

def test_comparison_with_all_people(monkeypatch):
    import scripts.experiments.correction22.replay_math as live
    monkeypatch.setattr(live,"bootstrap",lambda vals,qs: [min(vals),max(vals)])
    events=[]
    for i in (0,1):
        for name,x in [("splice",2),("local",4)]:
            score={k:dict(margin=0)for k in ("teacher","generic","base","ce","kl","mix")}
            score["feedback"]=dict(margin=x+i)
            events.append(dict(i=i,q=str(i),which=name,score=score,approved=False,covered=True,
                trained_with_reason=False,fragment=False,same=False,image=False,literal=False))
    z=aggregate(events)
    assert z["excess"]["mean"]==2
    a=z["local"]["all"]
    assert a["vs_generic"]["weighted"]==9/128
    assert a["covered"]==2 and a["reason_used"]==0 and a["vs_generic"]["to_new"]==2
