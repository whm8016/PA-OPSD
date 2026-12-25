import pytest
from scripts.experiments.correction22 import permitted as p
from scripts.experiments.correction22.permitted_check import choices


def old(n,ok=True,t=1,label="2",eligible=True):
    return dict(old=str(n),ok=ok,seconds=t,label=label,eligible=eligible)


def flags():
    return {k:k in ("stale","exact_time") for k in ("guided_end","transfer_end","flip","process",
                "unsupported","stale","error","progress","target","exact_time")}


def test_list_is_only_the_instruction():
    line="[4] [5]\n"+p.PREFIX
    assert p.permitted(line+p.START+"[7]、[3]"+p.ASK+p.END)==["7","3"]
    assert p.permitted(line+p.SKIP+p.END)==[]
    for bad in ["","[5]、[5]","[1] [2]","[2]、[1]、[4]","[6]另请[7]"]:
        with pytest.raises(AssertionError):
            p.permitted(line+p.START+bad+p.ASK+p.END)


def test_only_wrong_and_right_but_off_list():
    x,y=old(3,False),old(4,label="1")
    d=p.available([x,y],["4"])
    assert d["any_direct"] and d["only_wrong"] and not d["fit"] and d["partial_only"]
    d=p.available([x,y,old(5,eligible=False)],["4"])
    assert d["right"] and d["lost"] and d["other_right"] and not d["fit"]
    with pytest.raises(AssertionError):p.available([x,y],["3"])


def test_time_and_no_prior_success():
    d=p.available([old(3,t=86400),old(4,t=86399,label="?")],["3","4"])
    assert d["recent"] and not d["recent_fit"] and d["fit"]
    assert p.age(dict(current="2026-12-21T15:01:03",time="2026-12-20T15:01:03"))==86400
    with pytest.raises(AssertionError):
        p.age(dict(current="2026-12-21T15:01:03",time="2026-12-21T15:01:03"))
    x=p.available([old(3,False)],[])
    assert not x["required"] and x["only_wrong"] and not x["unrelated"]


def test_dedup_by_exposure_not_exhibition():
    x,y=old(3),old(3,False)
    assert p.available([x,y])["right"] and p.available([x,y])["wrong"]
    with pytest.raises(AssertionError):p.available([x,y],["3"])


def test_named_ignores_current_and_preserves_outside():
    ts=[dict(qid=["3"],seconds=90000,unresolved=False,flag=True)]
    g=p.named("[5]刚刚在[3][3]和[7]还有[99]","5",[old(3,t=90000),old(7,False)],["3"],flags(),ts)
    assert g["refs"]==["3","7","99"] and g["named_fit"] and g["wrong"] and g["outside"]
    assert g["stale_no_recent"] and g["stale_no_recent_fit"] and not g["transfer_end"]
    with pytest.raises(AssertionError):
        p.named("刚刚在[3]","5",[old(3,t=10)],["3"],flags(),ts)


def test_keep_unpaired_marks_in_both_sensitivity_limits():
    person=dict(q="5",entries=[old(1),old(2),old(3,label="1")],allowed=["1","2","3"])
    older={"5|1":"1","5|3":"2"}
    assert choices(person,older,"now")[1]=={"1","2"}
    assert choices(person,older,"both")[1]=={"2"}
    assert choices(person,older,"either")[1]=={"1","2","3"}
    assert choices(person,older,"use_earlier")[1]=={"2","3"}
