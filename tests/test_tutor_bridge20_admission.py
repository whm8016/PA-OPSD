"""Constructed comparisons only. No access to model outputs."""
from copy import deepcopy
import pytest

from scripts.experiments.tutor_bridge20.admission import ARMS, FIELDS, intersect, compare


def sample(key):
    return dict(key=key, text="constructed", wrong_strict=["1"], useful=["2"], safe=["2"],
                claims=[], metrics={**{k:int(k in ("read_strict","safe","useful")) for k in FIELDS},
                                    "rule":0, "tokens":1, "truncated":0, "empty":0})


def test_distinct_identifiers_not_counted_twice():
    a = sample("a")
    b = dict(a, useful=["4"], safe=["4"])
    assert intersect(a,b)==dict(wrong_strict=["1"], useful=[], safe=[])
    for kw in ({"text":"other"},{"key":"b"},{"safe":["5"]},{"wrong_strict":[]}):
        with pytest.raises(AssertionError):
            intersect(a,dict(b, **kw))


def test_all_unknown_or_repeated_responses_have_correct_denominator():
    r = [dict(pid=i, cluster=i%54, qid=i%54, active=i>=16, **{
        k:sample((i,k if i>=16 else "public")) for k in ARMS}) for i in range(147)]
    a,b,u=compare(r,deepcopy(r))
    assert len(u)==409
    assert a["read_strict"]["same"]==409
    assert b["arms"]["generic"]["wrong_strict"]["total"]==147
    assert b["delta"]["lesson-generic"]["safe"]["same"]==147
    with pytest.raises(AssertionError):
        compare(r,r[:-1])
    with pytest.raises(AssertionError):
        compare(r,r[::-1])


def test_locked_uses_actual_replay_keyed_mapping(tmp_path, monkeypatch):
    # Only the syntactic parser and the expensive matrix calculation are replaced.
    # This exercises replay()'s real lock checks and its keyed return value.
    from scripts.experiments.tutor_bridge20 import admission as m
    from scripts.experiments.tutor_admission_review20 import review

    stage, deck = tmp_path/"admit", tmp_path/"deck"
    marks, score = tmp_path/"marks01", tmp_path/"score01"
    for p in (stage,deck,marks,score):
        p.mkdir()
    monkeypatch.setattr(m,"DECK",deck)
    monkeypatch.setattr(m,"ROOT",tmp_path)
    monkeypatch.setattr(m,"STAGE",stage)
    m.dump(deck/"frozen.json",dict(synthetic=True))
    m.dump(stage/"verified.json",dict(synthetic=True))
    votes=[dict(key=f"{i:03}",pid=i,claims=[]) for i in range(147)]
    monkeypatch.setattr(review,"review",lambda d,p:(votes,{}))
    review.lock(deck,marks)
    people=[dict(pid=t["pid"],**{k:dict(key=t["key"],claims=[]) for k in ARMS}) for t in votes]
    m.lines(score/"people.jsonl",people)
    m.dump(score/"summary.json",{"all":{"example":True}})
    m.dump(score/"verified.json",dict(people=147,paired=441,unique=147,steps=0,api=0,
        files={p.name:m.sha(p) for p in score.iterdir()},
        lock=m.sha(marks/"lock.json"),source=m.sha(stage/"verified.json")))
    monkeypatch.setattr(m,"grouped",lambda a,b:{"example":True})
    assert m.locked(1)[0]==people
    votes[5]["key"]="changed"
    with pytest.raises(AssertionError):
        m.locked(1)
