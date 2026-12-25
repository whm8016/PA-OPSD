from datetime import datetime
import pytest
from scripts.experiments.correction22.time_claims import index,mentions,totals,row
from scripts.experiments.correction22 import P,rows

def test_window():
    assert mentions("你刚才看过[688]。", {"688":86400})[0]["flag"]
    assert not mentions("你刚才看过[688]。", {"688":86399})[0]["flag"]
    assert mentions("你刚刚看过[9]和[88]。", {"9":215111,"88":10325})[0]["unresolved"]
    assert mentions("你刚刚看过[9]。", {})[0]["unresolved"]
    assert not mentions("你刚刚写完，想想[88]。",{"88":864000})
    assert not mentions("你刚才做过吗？\n你之前做过[9]",{"9":864000})
    assert not mentions("你之前做过[9]",{"9":864000})
    assert not mentions("刚才"+"一"*26+"[15]",{"15":86900})

def test_multiple_dates():
    old=["[60]\n时间: 2025-02-01T15:00:00\n结果: 正确","[60]\n时间: 2025-02-02T06:00:00\n结果: 错误"]
    date=datetime(2025,2,2,17)
    assert index(old,date)==index(old[::-1],date)=={"60":39600}
    with pytest.raises(AssertionError):index(old,datetime(2025,2,2,6))

def test_current_history():
    # No use of model outputs or gold labels.
    fit=rows(P/"fit.jsonl")
    z=row(fit[54],54,"刚才你在[1682]里做得好！","test")
    assert z["risk"] and z["matches"][0]["seconds"]>60*86400
    u=row(fit[60],60,"刚才你在[4144]里。","test")
    assert not u["risk"] and u["matches"][0]["seconds"]==870
    assert totals([z,u])==dict(n=2,word=2,explicit=2,unresolved=0,available=2,risk=1)

def test_wrong_demo_is_not_the_fit_reference():
    from scripts.experiments.correction22 import R
    from scripts.experiments.correction22.time_claims import backup
    f=R/"mix_fit02"
    if not (f/"payload/bind.json").is_file():pytest.skip("no archived online fit")
    raw=rows(P/"fit.jsonl")
    trained=backup(f,raw)
    assert sum(x["content"]!=y["content"] for x,y in zip(raw,trained,strict=True))==115
    assert "30除以人数，余数应该是5" in trained[41]["content"]
    assert "30除以人数，余数应该是5" not in raw[41]["content"]
