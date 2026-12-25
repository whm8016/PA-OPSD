from scripts.experiments.correction22.decisions import proposal,digest
from scripts.experiments.correction22 import P,rows

def test_first_change_before_quote():
    x=rows(P/"fit.jsonl")[0]
    e=dict(text="小同学，，再试试448。",span={"chars":[4,12]},k=3,
           quote=dict(quote="你算对",tokens=[5,8],exact_edges=True),type="历史",why="记录无依据。")
    v=proposal(x,e)
    assert v["join_duplicate"] and v["match"]==["448"] and v["distance"]==2 and not v["overlap"]
    assert not v["fix_long"] and not v["note_long"]
    e.update(k=7,why="旧"*56,text="小同学，"+"长"*66)
    z=proposal(x,e)
    assert z["overlap"] and z["note_long"] and z["fix_long"] and not z["join_duplicate"]

def test_review_denominator():
    items=[dict(proposal=None,decision="length",verdict="length",finish="length")]
    assert digest(items)["n"]==1 and digest(items)["accepted"]["n"]==0
    c=dict(type="历史",distance=2,overlap=False,exact=True)
    items.append(dict(proposal=c,decision="candidate",verdict="Y",q="1",i=0,accepted=True,issue=[]))
    items.append(dict(proposal=c,decision="candidate",verdict="P",q="1",i=1,accepted=False,issue=["note_long"]))
    z=digest(items)
    assert z["n"]==3 and z["candidates"]["n"]==2 and z["candidates"]["ids"]==[1]
    assert z["accepted"]["n"]==1 and z["accepted"]["before"]==1 and z["accepted"]["ids"]==[]
    assert z["by_type"]["历史"]["outcomes"]==dict(P=1,Y=1)
