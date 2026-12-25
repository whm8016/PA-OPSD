"""Pure CPU checks on the locked trajectories. No models, API or GPUs."""
import math
import pytest
import torch
from scripts.experiments.correction22 import cue, R, rows
from scripts.experiments.correction22.edit import decode
from scripts.experiments.expert21 import encode, prompt


def test_rebuild_and_read():
    batch,meta=cue.frozen("cueplan01")
    assert len(meta)==len(batch)==128
    assert sum(bool(t["eligible"]) for t in meta)==22
    assert sum(t["math"] and not t["eligible"] for t in meta)==6
    assert sum(t.get("winner")==0 for t in meta)>1 and sum(t.get("winner")==1 for t in meta)>1
    assert {t["i"] for t in meta if t.get("replaced")}=={92,107}
    for t,x in zip(meta,batch,strict=True):
        if not t["eligible"]:
            assert "choices" not in x and "messages" not in x
            continue
        assert not {"winner","local","notes","q"}.intersection(x)
        m=t["local"]
        choices=x["choices"]
        assert choices[t["winner"]][0]==m["new"] and choices[1-t["winner"]][0]==m["old"]
        assert len(x["prefix"])==m["k"] and decode(x["prefix"])==m["retained"]
        assert set(x["messages"])==set(cue.ARMS)
        assert {len(prompt(msg)) for msg in x["messages"].values()}=={t["prompt_len"]}
        assert not any(c.isdigit() for c in t["notes"]["rule"])
        assert len(x["choices"][0]) and len(x["choices"][1])
        assert not m["trained_with_reason"]
    assert len({t["q"] for t in meta if t["eligible"]})==18
    assert len([t for t in meta if t["eligible"] and t["n_old"]==t["n_new"]])==5


@pytest.mark.parametrize("op",["early","later","target","pos","text"])
def test_bad_splice(op):
    t=rows(R/"cueplan01/labels.jsonl")[105]["local"]
    before=rows(R/"cueplan01/batch.jsonl")[105]["prefix"]
    ids=rows(R/"kl_fit02/result/rollouts.jsonl")[105]["tokens"]
    assert decode(before).endswith("相差了1")
    assert list(map(decode,cue.options(t,before,ids)))==["4-122=108","22-14=108"]
    if op=="early":before.pop()
    if op=="later":before.append(t["old"])
    if op=="target":t["new"]=t["old"]
    if op=="pos":t["k"]+=1
    if op=="text":t["raw"]="14"
    with pytest.raises(AssertionError):
        cue.options(t,before,ids)


def test_no_literal_in_guards():
    loc=dict(before="加",after="乘",old=encode("加")[0],new=encode("乘")[0])
    s="每款巧克力均可搭配每款水果糖。"
    cue.check_text(s,loc,encode(s))
    for trial in ("相乘。","相加。","分成2组。","<|endoftext|>","\ufffd"):
        with pytest.raises(AssertionError):cue.check_text(trial,loc,encode(trial))
    with pytest.raises(AssertionError):cue.check_text(s,dict(loc,new=encode(s)[0]),encode(s))
    with pytest.raises(AssertionError):cue.check_text(s,loc,encode(s[:-1]))


def test_no_late_word_moves_first():
    head=torch.zeros(152064)
    block=torch.zeros(3,152064)
    head[30]=3.
    block[0,30]=-9.
    block[1,31]=4.
    block[2,32]=5.
    w=cue.segment(head,block,[30,31,32])
    want=[n-math.log(152063+math.exp(n)) for n in (3.,4.,5.)]
    assert w["lp"]==pytest.approx(want,abs=1e-10)
    assert w["total"]==pytest.approx(sum(want),abs=1e-10)
    assert w["avg"]==pytest.approx(sum(want)/3,abs=1e-10)
    with pytest.raises(AssertionError):cue.segment(head,block,[30,31])
    bad=block.clone()
    bad[1,0]=float("nan")
    with pytest.raises(AssertionError):cue.segment(head,bad,[30,31,32])


def test_question_pairing_and_coverage(monkeypatch):
    def check(values,ids):
        assert len(values)==len(ids)
        if len(ids)==128:
            assert ids[4]==ids[8]=="A" and len([v for v in values if v])<=2
        else:assert ids==["A","A"]
        return [min(values),max(values)]
    monkeypatch.setattr(cue,"bootstrap",check)
    def row(i,u,v):
        d={}
        for a,val in zip(cue.ARMS,[u,v,v/2],strict=True):
            d[a]=dict(top=90 if val>0 else 11,margin=val,total=val,avg=val/2,direction=val/8)
        return dict(i=i,q="A",new=90,scores=d)
    pop=[dict(i=i,q="A" if i in (4,8) else str(i)) for i in range(128)]
    cases=[row(4,-1,3),row(8,1,0)]
    t=cue.summarize(cases,pop)
    assert (t["pool"],t["n"],t["questions"])==(128,2,1)
    m=t["margin"]["effects"]["rule-neutral"]
    assert (m["plus"],m["minus"],m["to_old"],m["to_new"])==(1,1,1,1)
    assert m["whole"]==3/128 and m["mean"]==1.5
    assert t["top"]["neutral"]==1 and t["top"]["rule"]==1
    assert t["avg"]["effects"]["rule-neutral"]["whole"]==1.5/128
