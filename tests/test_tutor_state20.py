"""Time and outcome separation using synthetic events and frozen metadata."""
from datetime import datetime, timedelta
import math
import pytest

from scripts.experiments.tutor_state20.features import Question, Entry, summarize, replay, weight, take_visible
from scripts.experiments.tutor_state20.score import run, choose, report
from scripts.experiments.tutor_state20 import K, METHODS
from scripts.experiments.tutor_loss20.cross_read import stats, dedup
from scripts.experiments.tutor_loss20.recency import individual
from scripts.experiments.tutor_loss20.report import NAMES
from scripts.experiments.tutor_readout20.audit import bind_hash


def item(q,a="方阵",b="花园",form=1,key=None):
    return Question(str(q),frozenset(["应用",a]),(form,),
                    frozenset([("知识","应用",a,b)]),frozenset([("知识","应用",a)]),key)


start=datetime(2021,1,1)


def test_counter_consumes_only_as_many_originals_as_shown():
    from collections import Counter
    left=Counter(["S","T","T"])
    assert [take_visible(left,t) for t in ["S","S","M","T","T","T"]]==[True,False,False,True,True,False]
    assert not any(left.values())


def e(q,t,y,**kw):
    return Entry(item(q,**kw),start+timedelta(days=t),y)


def test_separate_broad_related_by_branch_and_form():
    a=item("q",key=("A","边"))
    assert weight(a,item("p",a="年龄"),7)==(True,False,False,True,.5,False,0,False)
    assert weight(a,item("r",form=0,b="火柴",key=("A","边")),7)==(True,True,False,False,.5,True,.5,False)
    no=item("p")
    assert not weight(no,item("t"),1)[5]
    with pytest.raises(AssertionError):
        summarize(a,start,[e("r",0,1)])


def test_same_timestamp_and_future_do_not_affect_any_current_feature():
    history=[e(j,j,j%2) for j in range(20)]
    a,_=replay(history+[e(20,21,1),e(21,21,0),e(22,22,1)])
    b,_=replay(history+[e(22,22,0),e(21,21,1),e(20,21,0)])
    assert len(a)==3 and [x["n"] for x in a]==[20,20,22]
    assert a[0]["baseline"]==b[1]["baseline"]==.5
    assert a[0]["stats"]==a[1]["stats"]==b[1]["stats"]==b[0]["stats"]
    assert a[0]["y"]!=b[1]["y"]


def test_conflict_repeat_and_prior_denominator():
    history=[e(j,j,j%2) for j in range(20)]
    seq,c=replay(history+[e(20,21,0),e(20,21,1),e(1,22,1),e(24,23,0),e(24,23,0)])
    assert len(seq)==1 and seq[0]["q"]=="24"
    assert (c["conflict"],c["duplicates"],c["repeated"],c["cold"])==(1,2,1,20)
    assert seq[0]["stats"]["tag"]==(12.,23.,23)
    with pytest.raises(AssertionError):summarize(item("1"),start+timedelta(days=30),history)


def test_two_distinct_millisecond_targets_within_one_clock_second():
    es=[e(j,j,j%2) for j in range(20)]
    es.extend([Entry(item("w"),start+timedelta(days=21,milliseconds=224),1),
               Entry(item("v"),start+timedelta(days=21,milliseconds=333),0)])
    seq,_=replay(es)
    assert [t["n"] for t in seq]==[20,21]
    raw=individual(es,seq)
    assert math.isclose(raw["recent"]["mean"][0],run(seq)["recent"]["score"][0])


def test_no_supported_math_is_exact_fallback_and_k_ties():
    history=[e(j,j,j%2) for j in range(27)]
    seq,c=replay(history)
    a=run(seq)
    assert a["structure"]["score"]==a["personal"]["score"] and not a["structure"]["hit"]
    ps=[dict(metrics=a)]
    k=choose(ps)
    assert k["structure"]==min(K)
    r=report(ps,k)
    assert r["structure"]["diff"]["personal"]["delta"]==0
    assert set(r)==set(METHODS) and r["structure"]["active_delta"] is None


def test_same_person_weighting_and_text_dedup():
    def score(s):
        return dict(mean4=s,scores={k:s for k in NAMES[1:]},text=str(s))
    item=dict(question="1",responses=dict(a=score(5),b=score(1),c=score(5),d=score(3)))
    labels={bind_hash("1",str(i)):dict(main="P" if i==5 else "E") for i in (1,3,5)}
    ls=dedup(item,labels)
    assert len(ls)==3 and ls[0]["arms"]==["a","c"]
    r,_=stats([dict(i=1,qid="A",unique=ls)])
    assert r["pair"]["mean4"]["win"]==1 and r["pair"]["mean4"]["d"]==3
    assert r["distinct"]==3 and r["n"]==1
    item["responses"]["c"]["scores"]=None
    with pytest.raises(AssertionError):dedup(item,labels)
