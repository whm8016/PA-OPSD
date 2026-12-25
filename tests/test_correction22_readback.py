import pytest
from pathlib import Path
from scripts.experiments.correction22 import R, P, rows, read, lines, dump, sha, card
from scripts.experiments.correction22 import readback as bl, experience as ex
from scripts.experiments.correction22 import compare as cmp
from scripts.experiments.correction22.grade import check
from scripts.experiments.tutor_loss20.report import describe,matrix
from scripts.experiments.correction22 import PREV

def test_decks():
    for section,size,images in (("dev",140,54),("fit",128,46)):
        db=rows(P/(section+".jsonl"))
        texts={k:[dict(id=x["id"],text="abc" if k!="c" else x["id"]) for x in db] for k in "abc"}
        frames,key=bl.records(db,texts)
        assert len(frames)==size and sum(x["image"] for x in frames)==images
        assert all(len(x["answers"])==2 and "arms" not in x and "id" not in x for x in frames)
        assert all(sorted([len(u) for u in y["arms"]])==[1,2] for y in key)
        texts["b"][0]["id"]=texts["c"][1]["id"]
        with pytest.raises(AssertionError):bl.records(db,texts)

@pytest.mark.parametrize("s",["Ptt","X","Rt","Ut","Pfd","Pht","Dft","Ef","p","U "])
def test_inconsistent_codes(s):
    with pytest.raises(AssertionError):bl.decode(s,False)

def test_marks():
    z=bl.decode("Cdfm",True)
    assert z["direct"] and z["flip"] and z["process"] and z["unsupported"] and z["error"]
    assert bl.decode("X",True)["uncertain"]
    assert bl.decode("Pt",False)["transfer"]
    deck=[dict(n=1,image=False,answers=["a","b"])]
    assert len(bl.grade_batch("P/Cd 主语与减数交换",deck,1)[0]["judgments"])==2
    with pytest.raises(AssertionError):bl.grade_batch("P 主语与减数交换",deck,1)

def test_roundtrip(tmp_path):
    folder=tmp_path
    (folder/"batches").mkdir()
    db=rows(P/"dev.jsonl")
    by={k:[dict(id=x["id"],text="same",ntokens=1) for x in db] for k in "abc"}
    for k,ls in by.items():lines(folder/(k+".jsonl"),ls)
    deck,key=bl.records(db,by)
    lines(folder/"blind.jsonl",deck)
    lines(folder/"key.jsonl",key)
    dump(folder/"verified.json",dict(mode="dev",n=140,distinct=140,arms=list(by),seed=42022,files={p.name:sha(p) for p in folder.glob("*.jsonl")},rubric=sha(bl.RUBRIC)))
    bl.add(folder,1,"\n".join("U 测试使用占位" for x in deck))
    with pytest.raises(AssertionError):bl.add(folder,1,"U 测试无效重选")
    bl.lock(folder)
    assert all(len(ls)==140 and all(x["main"]=="U" for x in ls) for ls in bl.recover(folder).values())
    with pytest.raises(AssertionError):bl.add(folder,1,"U 测试无效重选")
    with (folder/"marks.jsonl").open("a") as f:f.write(" ")
    with pytest.raises(AssertionError):bl.recover(folder)

@pytest.mark.parametrize("field",["q","id","cluster","static","template"])
def test_leave_cluster(field):
    def mk(i):
        return dict(i=i,id=str(i)+"||id",q=str(i),cluster=str(i),static=str(i),template=str(i),failures={"state":True})
    x=mk(0); a=mk(1); b=mk(2); c=mk(3)
    a[field]=x[field]
    assert ex.eligible(x,"state",[a,b,c])==[2,3]
    c[field]=b[field]
    assert ex.eligible(x,"state",[a,b,c])==[2]
    a=mk(1);a["id"]="0||new"
    assert not ex.disjoint(x,a)

def test_donors():
    bank,records,tx=ex.build()
    assert len(records)==len(bank)==128
    assert all(len(t["sources"])>=2 for t in records)
    assert all(t["lengths"]["generic"]==t["lengths"]["lesson"] for t in records)
    assert sum(t["image"] for t in records)==46
    for t in records:
        assert all(ex.disjoint(bank[j],bank[t["i"]]) for j in t["sources"])
        assert all(ex.disjoint(bank[j],bank[k]) for j in t["sources"] for k in t["sources"] if k!=j)
    assert set(t["route"] for t in records)==set(ex.NOTES)
    db=rows(P/"fit.jsonl")
    assert all(x["public"]==y["public"] for x,y in zip(tx["public"],db,strict=True))
    # No donor support => both privileged conditions get exactly the same generic reminder.
    rec,one=ex.assign(bank[0],db[0],[],ex.generic())
    assert not rec["active"] and one["generic"]==one["lesson"]

def test_compare():
    prev=cmp.grades(PREV/"eval01")
    q=describe(matrix(prev["demo"]))
    assert q["n"]==140 and q["valid"]==140
    a=cmp.summary([1e-8,-1,1,0],cmp.EPS)
    assert a["equal"]==2 and a["minus"]==1 and a["plus"]==1
    f=lambda t:[dict(qid="a",id=str(i),error=e) for i,e in enumerate(t)]
    v=cmp.binary(f([True,True]),f([True,False]),"error")
    assert v["plus"]==1 and v["ci"]==[.5,.5] and v["count"]==1

def test_budget():
    assert check()["total"]<=436

def test_same_time_and_prompt_scopes():
    bits=cmp.evidence_groups()
    assert sum(bits["no_right"])==6 and sum(bits["silent_card"])==4
    assert all((not b) or a for a,b in zip(bits["no_right"],bits["silent_card"],strict=True))
    assert sum(bits["mixed"])+sum(bits["all_right"])+sum(bits["no_right"])==140

def test_identical_deployment_inputs_and_origin():
    from scripts.experiments.correction22.initial import original,align
    a,receipt=original()
    assert receipt["steps"]==receipt["api"]==0 and receipt["capped"]==9
    assert receipt["n"]==140 and receipt["qid"]==92
    assert receipt["deployment"]==dict(batch=12,greedy=True,cap=192)
    for k,value in (("prompt",[]),("prediction",""),("id","")):
        z=[dict(t) for t in a]
        z[-1][k]=value
        with pytest.raises(AssertionError):align(a,z)
    with pytest.raises(AssertionError):align(a[:-1],a[:-1])

def test_blind_start_and_extra_arm_do_not_change_official_groups():
    from collections import Counter
    from scripts.experiments.correction22 import ARMS
    dev=rows(P/"dev.jsonl")
    keys=["sft",*ARMS]
    fake={k:[dict(id=x["id"],text="equal" if i==0 else str(j)) for i,x in enumerate(dev)] for j,k in enumerate(keys)}
    deck,mapping=bl.records(dev,fake)
    assert Counter(len(u["answers"]) for u in deck)=={1:1,4:139}
    assert set(ARMS)=={"mix","ce","kl"}
    for row,links in zip(deck,mapping,strict=True):
        assert set(row)=={"n","stem","now","history","image","answers"}
        assert sorted(k for group in links["arms"] for k in group)==sorted(keys)
        for label,group in zip(row["answers"],links["arms"],strict=True):
            assert all(label==fake[k][links["i"]]["text"] for k in group)

@pytest.mark.parametrize("n",[1,24,67])
def test_on_paper_derivative(n):
    import torch
    from scripts.experiments.correction22.counterfactual import compute
    z=torch.tensor([.4,.2,.3,.1],dtype=torch.float64).log().requires_grad_(True)
    q=torch.tensor([.12,.46,.4,.02],dtype=torch.float64)
    p=z.softmax(-1)
    r=compute(p.detach(),q,0,1,n)
    loss=-z.log_softmax(-1)[0]/(2*n)+(q*(q.log()-z.log_softmax(-1))).sum()/2
    g=torch.autograd.grad(loss,z)[0]
    assert float(g[1]-g[0])==pytest.approx(r["mix_average"])
    assert (r["mix_average"]>0)==(n==1)
