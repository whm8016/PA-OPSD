"""Boundaries between mathematical facts, learner evidence and the teacher-only prompt."""
from dataclasses import replace
from datetime import timedelta
import json

import numpy as np
import pytest

from scripts.experiments.study_cards.math_state import BASE
from scripts.experiments.study_cards.math_state.chronology import scramble
from scripts.experiments.study_cards.math_state.common import stem, template
from scripts.experiments.study_cards.math_state.equations import certify
from scripts.experiments.study_cards.math_state.extension import adjust
from scripts.experiments.study_cards.math_state.history import components
from scripts.experiments.study_cards.math_state.state import (
    build, encode, event, relation, select_donor, swap, valid,
)
from scripts.experiments.study_cards.math_state.stock_check import parse
from scripts.experiments.study_cards.math_state.structure import extract
from scripts.experiments.study_cards.math_state.supervision import test_helpers as check_helpers
from scripts.experiments.study_cards.math_state.time_score import within, ARMS
from scripts.experiments.study_cards.math_teacher.prepare import messages


def records(name):
    return [json.loads(line) for line in (BASE/name).read_text("utf8").splitlines()]


@pytest.fixture(scope="module")
def items():
    return {x["q"]: x for x in records("inventory01/items.jsonl")}


def test_roles_and_separate_final_goal(items):
    b = lambda q: items[q]["body"]
    cur = extract(b("3261"))
    assert relation(cur,extract(b("770")))["ratio"]=="change_goal"
    assert relation(cur,extract(b("2189")))["ratio"]=="change_direction"
    assert certify(b("770"))["goal"]=="R"
    assert certify(b("3261"))["goal"]=="L+R"
    assert certify(b("3261").replace("27人","26人")) is None
    assert "audit_only" not in cur.record()
    assert len(cur.features())==34


def test_only_observed_digit_changes(items):
    old,cur=(certify(items[q]["body"]) for q in ("3816","3817"))
    assert old["audit_only"]==[350,260]
    assert cur["audit_only"]==[134,120]
    assert certify(items["3817"]["body"].replace("122","121")) is None
    assert extract(items["3817"]["body"]).digit=="subtrahend"
    assert extract(items["3816"]["body"]).digit=="minuend"


def test_one_step_conservation(items):
    a,b,c=[parse(items[q]["body"]) for q in ("1101","1104","2277")]
    assert a.record()["total_delta"]==0 and (a.left,a.right)==("小青","大朋")
    assert b.record()["total_delta"]==-20
    assert c.record()["changes"]==[-6,6]
    assert parse(items["2276"]["body"]) is None
    assert parse("甲、乙两班共有40人,甲班给乙班5人,乙班又给甲班2人.") is None
    assert parse("甲乙两人共有25个,再给乙5个,这时乙有几个.").record()["total_delta"]==5


def test_held_version_and_ideograms():
    text="甲有15个苹果,比乙的两倍多三只,乙有个苹果."
    v=adjust(text)
    assert v.ratio=="plus" and v.k=="2" and v.offset=="3"
    assert not adjust("甲的数量是乙的十二倍.").k=="2"
    assert template("甲有12个,乙有3个.")==template("甲有18个,乙有5个.")


def test_public_prefix_and_empty_group():
    r=next(z for z in records("panel02/samples.jsonl") if z["i"]==154)
    y=event(r["source"],200,hidden=True)
    assert y.ok is None and "结果:" not in y.raw
    old=[event(v,p) for v,p in zip(r["visible"],r["positions"],strict=True)]
    earlier=old[0]
    invalid=[replace(earlier,date=y.date),replace(earlier,date=y.date+timedelta(days=1)),
             replace(earlier,q=y.q),replace(earlier,pos=y.pos+1)]
    assert valid(y,old+invalid)==old
    assert build(y,old)==build(event(r["source"].replace("结果: 错误","结果: 正确"),200,True),old)
    with pytest.raises(AssertionError):
        build(y,old+invalid)
    assert build(y,[])["smooth"][:3]==[.5,1.,1]
    more=build(y,[*old,replace(old[-1],pos=199,ok=1)])
    assert len([x for x in more["detail"] if x["q"]=="770"])==1
    assert next(x["ok"] for x in more["detail"] if x["q"]=="770")==1


def test_swap_preserves_times_and_requires_equal_support():
    def group(y):
        return dict(y=y,lag=[11,1][:len(y)],dates=1,sessions=1,between=0)
    a=[group([0]),group([1]),group([])]
    b=[group([1]),group([0,1]),group([])]
    b[0]["lag"]=[30]
    result=swap(a,b)
    assert result[0]["y"]==[1] and result[0]["lag"]==[11] and result[1]==a[1]
    assert a[0]["y"]==[0] and encode(a)!=encode(result)
    donor=dict(student=1,runs=b,date="2021-01-01")
    assert select_donor([donor],a,1) is None
    assert select_donor([donor],a,2)==donor


def test_scrambled_nested_windows_and_ties():
    flags=np.array([0,1,1,0],dtype=int)
    mask=np.array([[0,0,1,1],[1,1,1,1]])
    locked=scramble(flags,np.zeros(4,dtype=bool),mask,np.random.default_rng(7))
    assert np.allclose(locked,.5)
    shuffled=scramble(flags,np.ones(4,dtype=bool),mask,np.random.default_rng(8))
    assert set(shuffled[:,0])=={.25,.5,.75} and np.allclose(shuffled[:,1],.5)
    rows=[dict(y=y,student=s,p={a:.79 for a in ARMS}) for s,y in [(1,1),(1,0),(2,1)]]
    _,result=within(rows,"student")
    assert result["auc"]["window"]==.5 and result["excluded"]==1


def test_teacher_only_and_no_advice_in_public():
    raw=next(t["public"] for t in records("panel02/pilot.jsonl") if t["i"]==154 and t["arm"]=="raw")
    saved=json.dumps(raw)
    a,b=[messages(raw,"770","own",v) for v in ["inverse","goal"]]
    assert json.dumps(raw)==saved and raw==messages(raw,"770","raw","goal")
    assert a!=b and a[1]["content"].startswith(raw[1]["content"])
    assert a[1]["content"].split("第二句的任务")[0]==b[1]["content"].split("第二句的任务")[0]
    assert "只供备课" not in raw[1]["content"]


def test_causal_shift_detach_and_masks():
    report=check_helpers()
    assert report["teacher_gradient"] is None and report["student_gradient"]>0
    assert report["max_error"]<1e-7 and report["training_steps"]==0
    assert report["rows"][0]["kl_coefficient"]==.5
    assert report["rows"][1]["ce_direct_norm"][1]==0
