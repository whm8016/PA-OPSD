from pathlib import Path
import pytest
from scripts.experiments.correction22 import transfer as t, R, rows,read,sha

def test_history_matching_one_based_indices():
    a=t.visible()
    assert len(a)==128 and sum(x["direct"] for x in a)==72
    assert sum(x["backup_transfer"] for x in a)==23
    assert a[0]["q"]=="448" and a[0]["old"]=="2275" and not a[0]["direct"]
    assert all(z["i"]==i and z["old"]!=z["q"] for i,z in enumerate(a))

def test_confirm_link_positions_not_only_presence():
    d=R/"transfermix01"
    cfg,data=t.load(d)
    assert cfg["n"]==128 and cfg["changed"]==19 and sum(x["accepted"] for x in data)==19
    assert read(d/"verified.json")["notes"]==sha(d/"notes.jsonl")
    z=next(x for x in rows(d/"notes.jsonl") if x["i"]==42)
    assert z["code"]=="T" and z["after"] and not z["at_k"]
    assert z["old"]=="2418" and data[42]["token"]=="我们"

@pytest.mark.parametrize("code",["187|数学|现在求高","2418|不是原话|现在求高","2418|求面积|先看不存在的图"])
def test_no_link_code_without_exact_history_and_text(code,tmp_path,monkeypatch):
    cfg,ls=t.load(R/"transfermix01")
    monkeypatch.setattr(t,"load",lambda d:(cfg,[ls[42]]))
    with pytest.raises(AssertionError):t.mark(tmp_path,"42T "+code+"|说明迁移依据")
    assert not list(tmp_path.iterdir())
