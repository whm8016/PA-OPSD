from scripts.experiments.correction22.wording import by_person,phrases,changes,WORDS
from scripts.experiments.correction22.readback import decode
import pytest

def item(code="Pt",ended=True):
    return dict(**decode(code,False),reply="你之前做过一道题，说明你已经掌握了。",truncated=not ended,empty=False)

def test_mask_excludes_partial_phrase_and_not_later_mentions():
    msg="  你之前做过一道题，说明你已经掌握了。"
    got=phrases(msg,2)
    assert got[WORDS[0]] and got["说明你"] and got["已经掌握"]
    assert not phrases(msg,4)[WORDS[0]]
    assert not phrases(msg,msg.index("明"))["说明你"]
    assert phrases(msg,msg.index("明"))["已经掌握"]
    assert not phrases("前面。你之前做过一道题")[WORDS[0]]
    assert not any(phrases(msg,len(msg)).values())
    with pytest.raises(AssertionError):phrases(msg,-1)

def test_transfer_not_inferred_from_intro_or_mention():
    assert by_person(item())["transfer_end"]
    assert not by_person(item("Dt"))["transfer_end"]
    assert not by_person(item("P",False))["guided_end"]
    assert by_person(item("P"))["non_specific"]
    assert not by_person(item("Pm"))["guided"]
    assert by_person(item("Pm"))["process_only"]
    assert not by_person(item("Pmh"))["process_only"]
    assert not by_person(item("U"))["guided_end"]
    assert not by_person(item("R"))["guided"]

def test_cluster_keeps_all_people():
    t=changes([1,1,0],[0,0,1],["a","a","b"])
    assert t["n"]==3 and t["questions"]==2 and t["plus"]==2 and t["minus"]==1
    assert t["equal_question"]==0 and t["diff"]==pytest.approx(1/3)
    assert t["leave_one_out"]==[-1,1] and t["ci"]==[-1,1]
    assert changes([0],[1],["x"])["leave_one_out"] is None
    with pytest.raises(AssertionError):changes([1],[],["x"])
