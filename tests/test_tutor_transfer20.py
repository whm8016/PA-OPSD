from collections import Counter
import math
import pytest
from scripts.experiments.tutor_transfer20.panel import panel,describe,differing,ASK,ids
from scripts.experiments.tutor_transfer20.score import summarize,at,get_values
from scripts.experiments.tutor_transfer20.gpu import prepare,jobs

@pytest.fixture(scope="module")
def data():
    return panel()

def test_public_panel(data):
    assert describe(data)==dict(n=140,qids=92,facts=362,distinct_unambiguous=360,mixed=110,empty=4,swap=85,n_queries=1730)
    a,b=map(ids,ASK.values())
    assert differing(a,b)==[(6,32664,28726)]
    assert ids("正确")==[88991] and ids(" 正确")==[71928,96,33956]
    assert ids("错误")==[32100] and ids(" 错误")==[93178,247,29056]
    for x in data:
        if x["swap"]:
            diff=differing(x["orig"]["prompt"],x["swap"]["prompt"])
            assert x["swap"]["edits"]==list(map(list,diff)) and len(diff)==6
            assert Counter(x["orig"]["prompt"])==Counter(x["swap"]["prompt"])
        assert all(key not in x for key in ("gold","answer","teacher","diagnosis"))

def test_mixed_old_attempts(data):
    clash=[x for x in data if len(x["facts"])!=len(x["visible"])]
    assert len(clash)==1
    assert all(y["num"]!="1315" for y in clash[0]["visible"])
    assert not clash[0]["mixed"] and clash[0]["swap"] is None
    assert {y["correct"] for y in clash[0]["facts"] if y["num"]=="1315"}=={False,True}

def test_causal_queries(data):
    for x in data:
        batch,starts,left=prepare(x,151645)
        for (which,index,p,q),seq,start in zip(jobs(x),batch,starts,strict=True):
            assert start>=left and seq[:start+1]==p+q["pre"]
            targets=q.get("target",[])
            assert seq[start+1:start+len(targets)]==targets[:-1]
            assert all(v==151645 for v in seq[start+max(1,len(targets)):])
            if targets:
                assert targets==ids(q["num"]+"]") and targets[-1]==60

def test_branch_accuracy_vs_blanket_preference():
    judge={"1":dict(yes=.85,no=.03,neutral=.02),"2":dict(yes=.85,no=.03,neutral=.02)}
    a=at(dict(pick={"yes":{"1":.55,"2":.01},"no":{"1":.55,"2":.01}},judge=judge),["1"],["2"])
    assert abs(a["pick_gap"])<1e-12 and abs(a["judge_gap"])<1e-12
    assert a["pick_strict"]==a["judge_strict"]==0
    judge["2"]=dict(yes=.03,no=.85,neutral=.02)
    b=at(dict(pick={"yes":{"1":.55,"2":.01},"no":{"1":.01,"2":.55}},judge=judge),["1"],["2"])
    assert math.isclose(b["pick_gap"],.54) and math.isclose(b["judge_gap"],.82)
    assert b["pick_strict"]==b["judge_strict"]==1

def test_reduction_and_right_bracket(data):
    observations=[]
    for x in data:
        result=[]
        for g,i,p,q in jobs(x):
            if q["task"]=="pick":
                logp=[math.log(.1)]*len(q["target"])
                prob=math.prod(math.exp(x) for x in logp)
            else:
                logp={k:math.log(.25) for k in q["options"]}
                prob={k:math.exp(v) for k,v in logp.items()}
            result.append(dict(index=i,group=g,p=prob,logp=logp))
        observations.append(dict(id=x["id"],results=result))
    outcome,all_people=summarize(data,observations,"test")
    assert len(all_people)==140
    assert outcome["all"]["recent"]["n"]==140 and outcome["all"]["judge_gap"]["n"]==110
    assert outcome["swap"]["pick_average"]["n"]==85
    assert all(abs(row["actual"]["pick_gap"])<1e-12 for row in all_people)
    observations[0]["results"][0]["logp"].pop()
    with pytest.raises(AssertionError):
        get_values(data[0],observations[0])
