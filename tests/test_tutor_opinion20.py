import pytest
from scripts.experiments.tutor_loss20.opinion import input_cards, parse, agreement

def sample(i,ok):
    return dict(i=i,id=str(i),question=str(i),draft="原稿",visible=[],counts={},
                dk={"kind":"used","review":"x"+str(i),"code":"V"},
                own={"kind":"used" if ok else "retain","review":"y"+str(i),"code":"X"})

def test_opinion_common_cases_only_and_no_labels():
    rows=[sample(i,i%3>0) for i in range(12)]
    cards,keys=input_cards(rows)
    assert (cards,keys)==input_cards(rows)
    assert len(cards)==8
    assert {k["A"] for k in keys}=={"dk","own"}
    assert {int(m["question"]) for m in cards}=={1,2,4,5,7,8,10,11}
    for i,(r,k) in enumerate(zip(cards,keys),1):
        assert r["index"]==i==k["index"]
        assert set(r)=={"index","question","draft","visible","counts","A","B"}
        assert r["A"]==rows[k["i"]][k["A"]]["review"]
        assert r["B"]==rows[k["i"]][k["B"]]["review"]
        assert k["A"]!=k["B"]
    with pytest.raises(AssertionError):
        input_cards(rows+rows[:1])

def test_opinion_blind_lock_fail_closed():
    deck=[{"index":1},{"index":2}]
    raw="1\tV\tX\t此项有理\t此项错误\n2\tN\tC\t原句没错\t还需条件"
    got=parse(raw,deck)
    assert (got[1]["A"],got[1]["why_B"])==("N","还需条件")
    for s in [raw.replace("2","1"),raw.replace("V","VN"),raw.replace("此项有理",""),raw.splitlines()[0],raw+"\n"+raw]:
        with pytest.raises((AssertionError,ValueError)):
            parse(s,deck)

def test_opinion_agreement_uses_both_margins():
    a=agreement([("V","V"),("V","X"),("X","X"),("X","X")])
    assert a["same"]==.75 and a["cohen"]==.5 and a["confusion"]["V"]["X"]==1
    assert agreement([("V","V")])["cohen"] is None
    assert agreement([("V","X"),("X","V")])["cohen"]==-1
