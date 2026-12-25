import inspect
import pytest

from scripts.experiments.main24 import HERE, R, UUID, OLD, DEV, FIT, read, rows, sha
from scripts.experiments.main24 import execute, fast, readout, rejoin, remote_fast, run
from scripts.experiments.main24 import baseline,boundary,review,history_scores,signals,feedback


def test_transport_epoch_gates():
    assert rejoin.gate()["unavailable"]==["equal_smoke01","probe_smoke01"]
    assert run.UUID==execute.UUID==UUID and run.PORT==21592
    with rejoin.bound():
        assert run.UUID==execute.UUID==rejoin.GPU!=UUID and run.PORT==21647
        assert execute.device(R/"equal_fit02")==rejoin.GPU
        for old in ("equal_smoke01","deskequal_fit61","probe_smoke01"):
            assert execute.device(R/old)==UUID
    assert run.UUID==execute.UUID==UUID and run.PORT==21592
    assert run.queued is execute.queued
    assert not any(rejoin.NAME.fullmatch(p) for p in ("equal_fit01","./equal_smoke02","control_fit02","deskfast_fit62"))
    assert "CREATE_NO_WINDOW" in inspect.getsource(rejoin.start)
    assert rejoin.per_card().__name__=="launch"


def test_new_bupt_payload(tmp_path):
    a=tmp_path/"equal_smoke02"
    b=tmp_path/"equal_fit02"
    execute.package(a,"equal",True)
    execute.package(b,"equal",False)
    x=execute.validate_inputs(a)
    assert x==dict(execute.validate_inputs(b),smoke=True)
    assert x["uuid"]==rejoin.GPU and x["opening_multiplier"]==1
    assert sha(a/"payload/fit.jsonl")==sha(FIT) and sha(a/"payload/dev.jsonl")==sha(DEV)
    assert all(sha(a/"payload"/k)==sha(OLD/"payload"/k) for k in ("code.zip","gpu.py","deterministic.py"))
    import json
    (a/"payload/bind.json").write_text(json.dumps(dict(x,uuid=UUID)),encoding="utf8")
    with pytest.raises(AssertionError):
        execute.validate_inputs(a)


def test_real_worker_reuses_frozen_generation_loop():
    source=remote_fast.worker()
    start="init=warm.weights(source)"
    assert source.split(start)[1]==(HERE/"fast_gpu.py").read_text("utf8").split(start)[1]
    assert "OPSD_EXPECTED_CARD" in source and "torch.inference_mode()" in source
    assert "backward(" not in source and "optimizer" not in source
    assert read(fast.LOCKED/"locked.json")["code"]==sha(HERE/"fast.py")
    assert remote_fast.probe.CODE["code.zip"]==sha(OLD/"payload/code.zip")
    for smoke,count in [(True,10),(False,302)]:
        data=fast.inputs(smoke)
        plan=[(v["i"],k) for k,v in remote_fast.schedule(data)]
        assert len(plan)==len(set(plan))==count
        for x in data:
            assert [k for i,k in plan if i==x["i"]]==(list(fast.ORDER) if x["active"] else ["public"])


def test_same_historical_answers_for_mixed_reading():
    paths=readout.public(["archive"])
    assert list(paths)==["M0b","M1b","M2b"]
    assert sha(paths["M2b"])==sha(OLD/"result/responses.jsonl")
    for p in paths.values():
        assert len(rows(p))==140


def test_history_exposure_and_real_prompts():
    proof=read(R/"boundary01/verified.json")
    assert proof["rule"]==sha(readout.EXTRA) and proof["dev"]==sha(DEV) and proof["train"]==sha(FIT)
    assert proof["groups"]["all"]["text"]==86
    data=read(boundary.G/"targets/exposure.json")
    assert boundary.classify(rows(DEV),data)==rows(R/"boundary01/overlap.jsonl")
    for d in proof["streams"].values():
        assert d["n"]*199==d["strict"]+d["tied"]
    assert proof["groups"]["pool_history"]["n"]==64 and proof["groups"]["strict"]["n"]==72


def test_cause_annotations_never_modify_codes(tmp_path):
    marked={1:(["PH","MK","M","M"],"explanation")}
    p=tmp_path/"error001.tsv"
    for bad in ("A R C A","- - R A","- R C X"):
        p.write_text("1\t"+bad+"\n",encoding="utf8")
        with pytest.raises(AssertionError):
            readout.causes(tmp_path,marked)
    p.write_text("1\t- R C A\n",encoding="utf8")
    assert readout.causes(tmp_path,marked)=={1:["-","R","C","A"]}
    (tmp_path/"error002.tsv").write_text(p.read_text("utf8"),"utf8")
    with pytest.raises(AssertionError):
        readout.causes(tmp_path,marked)


def test_changed_reply_flow_vs_unresolved_and_direct_answer():
    def batch(codes,who):
        detail=dict(n=0,outside=[],never=[],tied=[],empty=False,cap=False)
        return [dict(i=i,q=str(i%3),image=c[0]=="I",code=c,id=str(i),local=baseline.record(c,detail),
                     cause="R" if c[0]=="M" else "-",
                     features=dict(body=str(i)+who,end=True,open=False,visible=False,words=11))
                for i,c in enumerate(codes,1)]
    before=batch(["M","M","M","P","W","IH","PL"],"L")
    after=batch(["P","PD","U","M","M","IL","PH"],"R")
    z=review.flow(after,before)
    assert z["indices"]["math_to_step"]==[1]
    assert z["indices"]["math_to_other"]==[2,3]
    assert z["indices"]["step_to_math"]==[4] and z["indices"]["other_to_math"]==[5]
    assert z["counts"]["risk_reduced_link"]==1 and z["counts"]["new_risk"]==1
    assert z["metrics"]["M"]["n"]==6 and z["metrics"]["assertion"]["n"]==7
    assert review.report(after)["causes"]=={"A":0,"R":2,"C":0}
    after[3]["features"]=before[3]["features"]
    with pytest.raises(AssertionError):
        review.flow(after,before)


def test_same_prefix_before_and_after_weight_change():
    initial=rows(OLD/"result/rollouts.jsonl")
    original=rows(feedback.F/"train.jsonl")
    notes=rows(feedback.F/"review.jsonl")
    t=signals.tokenizer()
    assert initial[0]["response"].endswith("<|im_end|>")
    assert t.decode(initial[0]["tokens"],skip_special_tokens=False)==initial[0]["response"]
    assert t.decode(initial[0]["tokens"],skip_special_tokens=True)!=initial[0]["response"]
    details=[signals.one(i,v,h,w,"historical",w,t)
             for i,(v,h,w) in enumerate(zip(original,notes,initial,strict=True),1)]
    stats=signals.describe(details)
    assert (stats["n"],stats["tokens"],stats["history_first"],stats["math_first"])==(128,21581,63,16)
    assert stats["mean_first_weight"]==pytest.approx(.13316847404)
    assert stats["greeting"]==101 and stats["exact_old"]==128 and not stats["localized"]
    assert signals.area(101,[0,101],3)==24/117
    assert signals.area(101,[0,101],1)==8/101 and signals.area(101,[24,27],1)==0
    assert signals.area(10,[6,10],1)==.5
    assert signals.prefix([2,4,7],[2,4])==2
    assert signals.prefix([0,1,3],[0,5])==1
    assert signals.prefix([],[1])==0
    smoke=R/"equal_smoke02"
    old=signals.compare_old(smoke)
    assert old["max_error"]<.002 and len(old["first"])==4


def test_existing_score_decomposition():
    grades=baseline.retrieval()
    x,y=grades["M2"],grades["M1"]
    parts=[history_scores.bucket(i,j) for i,j in zip(x,y,strict=True)]
    z=history_scores.compare(x,y,parts)
    assert z["all"]["scores"]["content"]["total"]==4.25
    assert z["image"]["scores"]["content"]["total"]==9
    assert z["text"]["scores"]["content"]["total"]==-4.75
    assert z["added"]["n"]==20 and z["removed"]["n"]==12
    assert z==read(R/"prior01/verified.json")["pairs"]["M2_M1"]
