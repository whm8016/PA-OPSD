"""Contrast a previous joint run with the locked repeat. No model calls or new ratings."""
import re
import sys

from . import R, DK, DEV, BASE, SRC, sha, rows, lines, read, dump, hidden
from .grade import CFG, OLD_CFG, OLD, replay, deck
from .report import matrix, describe, contrast
from ..dk_teacher128 import qid


def exact(p):
    j=read(p/"verified.json")
    a=read(p/"returned.json")
    assert a["exit"]==0 and all(sha(p/name)==h for name,h in a["files"].items())
    assert j["sha"]==sha(p/"result/responses.jsonl")
    assert read(p/"payload/bind.json")["parent"]==read(p/"result/done.json")["teacher"]==BASE
    return j


def initial(small):
    assert len(small)>=2
    assert all(s["steps"]==1 and s["n"]==4 for s in small)
    assert len({s["sha"] for s in small})==len({s["student"] for s in small})==1
    assert sorted(s["device"] for s in small)==[1,1,2]
    return dict(repeats=len(small),student=small[0]["student"],answers=small[0]["sha"])


def same_conditions(before, after, fields):
    for a,b in zip(before,after,strict=True):
        assert all(a[k]==b[k] for k in fields)
    return len(before)


def step_differences(a,b):
    assert same_conditions(a,b,("id","prompt","teacher","gold","weight","keep"))==128
    assert all(all(x[k]==y[k] for k in ("tokens","ce","kl","ce_gradient","kl_gradient"))
               for x,y in zip(a[:4],b[:4],strict=True))
    return [dict(i=i+1,same_tokens=x["tokens"]==y["tokens"],same_ce=x["ce"]==y["ce"],
                 same_kl=x["kl"]==y["kl"],same_ce_grad=x["ce_gradient"]==y["ce_gradient"],
                 same_kd_grad=x["kl_gradient"]==y["kl_gradient"])
            for i,(x,y) in enumerate(zip(a,b,strict=True))]


def compare():
    old,new=DK/"joint01",R/"b0_fit01"
    combined=R/"comparison01"
    smokes=[]
    for name in ("b0_smoke02","b0_smoke03","b0_smoke04"):
        p=R/name
        j=exact(p)
        command=read(p/"launched.json")["command"]
        ids=[u for u in [1,2] if read(R/f"access0{u}"/"access.json")["uuid"] in command]
        assert len(ids)==1 and j['student']==sha(p/"result/adapter/adapter_model.safetensors")
        smokes.append(dict(name=name,device=ids[0],**j))
    locked=initial(smokes)
    for p in [old,new]:
        j=exact(p)
        assert (j["steps"],j["n"])==(32,140) and sha(p/"payload/dev.jsonl")==sha(DEV)
        t=read(p/"result/done.json")
        assert t["steps"]==32 and t["seed"]==42 and t["params"]==392
    assert read(OLD/"config.json")==OLD_CFG
    assert read(R/"grades01/verified.json")["config"]==CFG
    receipt=read(combined/"verified.json")
    assert all(sha(combined/f)==h for f,h in receipt['sha'].items())
    sc,_=deck.source()
    refs=rows(OLD/"joint.jsonl")
    archived=rows(DK/"final01/responses.jsonl")
    now=rows(combined/"responses.jsonl")
    data=rows(DEV)
    ag,bg=[rows(p/"result/responses.jsonl") for p in (old,new)]
    assert same_conditions(ag,bg,("id","prompt","prediction"))==140
    audits=[]
    for x,y,q,r,b,a,d in zip(ag,bg,refs,archived,now,rows(R/"grades01/b0.jsonl"),data,strict=True):
        original=r["joint"]
        assert x["id"]==q["id"]==b["id"]==a["id"]==original["id"]==d["id"]
        # The original LongTutor entry normalizes whitespace when constructing
        # the judge prompt. Keep byte-identical answers a separate count.
        assert original["pred"]==q["pred"]==sc._norm_text(x["content"])
        v=replay(sc,q,OLD/"calls")
        assert v["scores"]==original["judgment"]["scores"]
        current=b["responses"]["b0"]
        assert current["text"]==y["content"] and a["scores"]==current["scores"]
        same=x["content"]==y["content"]
        same_item=sc._norm_text(x["content"])==sc._norm_text(y["content"])
        assert same_item==(q["key"]==a["key"])
        if same_item:assert current["reused"] and current["scores"]==v["scores"]
        audits.append(dict(i=b["order"],qid=qid(d),same=same,same_item=same_item,identical_tokens=x["tokens"]==y["tokens"],
                           previous=v,locked=current["record"],old_key=q["key"],new_key=a["key"]))
    ix=[u["qid"] for u in audits]
    assert len(set(ix))==92
    before,after=(matrix([s[k] for s in audits]) for k in ("previous","locked"))
    histories=step_differences(*(rows(p/"result/rollouts.jsonl") for p in (old,new)))
    steps=[rows(p/"result/steps.jsonl") for p in (old,new)]
    assert all(len(g)==32 and all(h["base_equal"] and h["updated"] for h in g) for g in steps)
    s0,s1=steps[0][0],steps[1][0]
    assert s0["direct_grad"]==s1["direct_grad"]
    meta=dict(locked=locked,n=len(audits),same=sum(s['same'] for s in audits),
              same_tokens=sum(s["identical_tokens"] for s in audits),score=contrast(after,before,ix),
              previous=describe(before),new=describe(after),train_same=sum(s["same_tokens"] for s in histories),
              same_grad=sum(s["same_ce_grad"] and s["same_kd_grad"] for s in histories),
              first_grad=[s["grad"] for s in (s0,s1)],first_logit=[s["logit_delta"] for s in (s0,s1)])
    return meta,audits,histories,smokes


def report(v):
    s=v["score"]["mean4"]
    return f"""# 相同起点、相同目标能否复现同一份首答

|运行|四维均分|第一步参数梯度长度|第一步输出变化长度|
|---|---:|---:|---:|
|先前联合 128|{v['previous']['mean']['mean4']:.3f}|{v['first_grad'][0]:.7f}|{v['first_logit'][0]:.5f}|
|确定性 B0|{v['new']['mean']['mean4']:.3f}|{v['first_grad'][1]:.7f}|{v['first_logit'][1]:.5f}|

先前 [joint01](../../dk_teacher128_20261220_r1/joint01/) 和新 [B0](../b0_fit01/) 都从同一 420 SFT 起点，以原正文 CE、冻结教师正向 KL 各半，开头八位置三倍，四人一批，运行 32 步，起始种子 42。128 份学生输入、教师输入、参考词元一致，首四人采样、两路损失与直接梯度均相同，参数层面的更新读数出现差别。全程 {v['train_same']}/128 份采样逐词相同，{v['same_grad']}/128 份两路直接梯度均相同。

部署逐人输入与预测诊断都相同，140 份中仅 {v['same']} 份全文相同。按题号 92 簇配对重抽 20,000 次，种子 42。B0 减先前联合四维差 {s['mean']:+.3f}，95% 区间 [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]，胜 / 平 / 负为 {s['win']} / {s['tie']} / {s['loss']}。本表在看到比较分数后补做，使用过往有效回执，新增请求为零。指令、数值路径、硬件和记录方式等因素不能各自归因，差值不能解释为确定性设置的收益。

本次两张卡的三次四人确定性基准短批，更新后 LoRA 与开发前四人输出的文件散列均相同。它支持本轮对照的共同起点，无法保证两张卡跑完 32 步仍逐位一致。结论以同批同协议的配对为主。
"""


def main():
    hidden()
    tag,=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag)
    p=R/tag
    p.mkdir()
    dump(p/'input.json',dict(inputs={q.as_posix():sha(q) for q in
        (R/'plan.json',R/'comparison01/verified.json',DK/'joint01/verified.json',DK/'final01/responses.jsonl',
         R/'b0_fit01/verified.json',R/'grades01/verified.json',OLD/'joint.jsonl')},source=sha(SRC/'replication.py')))
    v,data,train,small=compare()
    dump(p/'summary.json',v)
    lines(p/'paired.jsonl',data)
    lines(p/'training.jsonl',train)
    lines(p/'smokes.jsonl',small)
    (p/'复现核对.md').write_text(report(v),encoding='utf8')
    dump(p/'verified.json',dict(api=0,steps=0,n=len(data),files={q.name:sha(q) for q in p.iterdir()}))
    print(v['n'],v['same'],v['train_same'],v['score']['mean4'])


if __name__=="__main__":main()
