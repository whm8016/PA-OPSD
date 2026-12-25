from copy import deepcopy
from pathlib import Path
import pytest
from scripts.experiments.education21 import probe as p
from scripts.experiments.education21 import blind

@pytest.fixture(scope='module')
def source():
    return p.draft_source()

def test_pool(source):
    m,j,t=p.assemble(source)
    assert sum(x["active"] for x in m)==60
    assert len(j)==len(t)==128
    for x,y,z in zip(source,m,j):
        for k in y["sources"]:
            a=source[k]
            assert a["bad"] and a["group"]==x["group"]
            assert p.distinct(x,a) and all(p.distinct(a,source[j]) for j in y["sources"] if k!=j)
        h=z["chats"]["public"][1]["content"]
        assert "学情记录" in h and "教学策略" in h and "预测诊断" in h and "可引用历史" in h
        assert "question_" not in h and not p.re.search(r'\[\d+\]',h)
        assert "从中选与本题最相关的一题" not in h and "备课提醒" not in h
        a,b,c=z["prompts"].values()
        if y["active"]:
            assert len(y["sources"])>=2 and len(b)==len(c)==len(a)+32
            assert a!=b and b!=c
        else:assert a==b==c
        # Flipping this target's error label cannot change its own retrieval.
        altered=list(source)
        altered[x["i"]]=x|{"bad":not x["bad"]}
        assert p.witness(x,source)==p.witness(x,altered)

def fake(job,smoke,monkeypatch):
    cfg=p.package(job,smoke)
    data=p.rows(job/"payload/jobs.jsonl")
    done=dict(stage="probe",smoke=smoke,arms=p.ARMS,n=len(data),seed=42,steps=0,api=0,params=392,
          deterministic=True,warm=p.BASE,base=cfg["revision"],files=9,bind=p.sha(job/"payload/bind.json"),
          responses=len(data)*3,batches=[12] if smoke else [12]*10+[8],stops=[151645],controls=0,repeats=0)
    r=job/"result"
    r.mkdir()
    records=[]
    for j in data:
        answers={name:dict(prompt=item,tokens=[151645],content="") for name,item in j["prompts"].items()}
        records.append(dict(i=j["i"],id=j["id"],width=j["width"],batch=j["batch"],outputs=answers))
        if j["prompts"]["public"]==j["prompts"]["generic"]:
            done["controls"]+=1
            done["repeats"]+=1
    p.dump(r/"done.json",done)
    p.lines(r/"first.jsonl",records)
    reply=p.verify(job)
    assert reply["ok"] and reply["empty"]==dict.fromkeys(p.ARMS,len(data))
    tampered=deepcopy(records)
    tampered[0]["outputs"]["lesson"]["prompt"][-1]=-1
    with pytest.raises(AssertionError):p.check_outputs(data,tampered,[151645])
    tampered=deepcopy(records)
    tampered[0]["outputs"]["lesson"]["content"]="文字冲突"
    with pytest.raises(AssertionError):p.check_outputs(data,tampered,[151645])
    with pytest.raises(AssertionError):p.check_outputs(data,records[:-1],[151645])

def test_package_and_negative(tmp_path,source,monkeypatch):
    monkeypatch.setattr(p,"draft_source",lambda:source)
    with pytest.raises(AssertionError):p.package(tmp_path/"wrong",False)
    fake(tmp_path/"demo_smoke",True,monkeypatch)
    fake(tmp_path/"demo_full",False,monkeypatch)
    assert p.device().count("(8, 12)")==2
    full=tmp_path/"demo_full"
    batch=tmp_path/"mock_reading"
    blind.prepare(full,batch)
    blind.lock(batch,1,128,"\n".join(f"{i} U 空回复" for i in range(1,129)))
    result=blind.analyze(full,batch,tmp_path/"mock_analysis")
    assert not result["allow"] and result["counts"]["all"]["lesson"]["empty"]==128
    assert result["paired"]["generic"]["error"]["interval"]==[0.,0.]
