import json
import pytest
from scripts.experiments.tutor_feedback20 import __main__ as entry

def test_fit_filters_non_gpu_reports_and_rejects_wrong_arm(tmp_path,monkeypatch):
    def add(tag,data):
        q=tmp_path/tag
        q.mkdir()
        (q/"verified.json").write_text(json.dumps({"tag":tag,"ok":True,**data}),"utf8")
    monkeypatch.setattr(entry,"R",tmp_path)
    monkeypatch.setattr(entry,"fingerprint",lambda x:{"code":x})
    add("audit",{"n":128})
    add("probe",dict(stage="probe",smoke=False,code={"code":"probe"},go_fit=True))
    add("pilot",dict(stage="fit",smoke=True,arm="live",student="sft420",code={"code":"fit"}))
    assert entry.gate("fit",False,"live","sft420")==dict(probe="probe",smoke="pilot")
    for arm,student in (("always","sft420"),("live","wrong")):
        with pytest.raises(AssertionError):entry.gate("fit",False,arm,student)

def test_unsigned_study_cannot_replace_real_update(tmp_path,monkeypatch):
    p=tmp_path/"report"
    p.mkdir()
    (p/"verified.json").write_text('{"ok": true, "tag":"report","smoke": true}',"utf8")
    monkeypatch.setattr(entry,"R",tmp_path)
    with pytest.raises(AssertionError):entry.gate("fit",True,"live","sft420")
