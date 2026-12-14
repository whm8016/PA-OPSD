import json
import pytest
import torch

from scripts.experiments.math_tutor_opd.predict_first_error import predict, validate_record
from scripts.experiments.math_tutor_opd import predict_first_error as deployment


class PrefixReader:
    def __init__(self):
        self.seen=[]

    def steps(self,question,steps):
        self.seen.append(list(steps))
        raw=torch.tensor([1.,-2.,1.5][:len(steps)])
        return torch.ones(len(steps),2),raw,None


def test_live_never_reads_past_the_reported_stop():
    row={"id":1,"question":"q","steps":["one","two","three"]}
    head={"weight":torch.zeros(1,2),"bias":torch.zeros(1)}
    reader=PrefixReader()
    out=predict(reader,head,row,"live",.5)
    assert out["first_error"]==2 and out["step_text"]=="two" and out["observed_steps"]==2
    assert reader.seen==[["one"],["one","two"]]
    submitted=predict(reader,head,row,"submitted",0.)
    assert submitted["observed_steps"]==3 and len(submitted["position_probabilities"])==4
    assert abs(sum(submitted["position_probabilities"])-1)<1e-12


def test_prediction_accepts_only_the_public_schema():
    with pytest.raises(ValueError):
        validate_record({"question":"q","steps":["one"],"reference":"private"})
    with pytest.raises(ValueError):
        validate_record({"question":"q","steps":"one"})
    assert validate_record({"question":"q","steps":["","two"]})==("q",["","two"])


def test_load_policy_rejects_a_changed_bias_with_the_same_head(tmp_path,monkeypatch):
    def store(path,values):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(values),encoding="utf8")
    seed=20261212
    run=tmp_path/"run";fit=run/f"seed_{seed}/formal";fit.mkdir(parents=True)
    torch.save({"weight":torch.ones(1,2),"bias":torch.zeros(1)},fit/"online.pt")
    weights={"online":deployment.sha(fit/"online.pt")}
    store(fit/"receipt.json",{"weights":weights})
    lock=run/"frozen_01/lock.json"
    store(lock,{"weights":{str(seed):weights},"thresholds":{"online":{"t":.5}}})
    store(run/"scores_01/status.json",{"main_lock":deployment.sha(lock)})
    cal=tmp_path/"cal/calibration.json"
    store(cal,{"base":deployment.sha(lock),"intercept":{"online":.1}})
    pred=cal.parent/"stepverify_frozen/lock.json"
    store(pred,{"calibration":deployment.sha(cal)})
    store(cal.parent/"stepverify_scores/summary.json",{"lock_sha":deployment.sha(pred)})
    monkeypatch.setattr(deployment,"RUN",run)
    monkeypatch.setattr(deployment,"CAL",cal)
    assert deployment.load_policy(seed,"submitted")[1]==.1
    store(cal,{"base":deployment.sha(lock),"intercept":{"online":.9}})
    with pytest.raises(ValueError,match="submission calibration"):
        deployment.load_policy(seed,"submitted")
