"""Local replay and paired summaries of a forced binary readout, never first-answer scores."""
import math
from pathlib import Path
from statistics import mean
import sys
from . import dev_readout_dispatch as cli
from . import probe_compare as pc
from . import archive_check as archive
from .dev_readout import ARMS, n, build, inventory, DEV
from ..tutor_evolve20.lesson import prompt,encode


def replay(dev,returned,records):
    events,empty=inventory(dev)
    p,s,batches=build(dev,prompt,encode)
    assert returned==dict(prompts=p,suffixes=s,batches=[[list(k) for k in b] for b in batches])
    targeted={f"{x['index']}.{x['pos']}":x for x in events}
    controls={f"{i}.0":dict(index=i,id=dev[i-1]["id"]) for i in empty}
    assert len(records)==len(ARMS)*(len(targeted)+len(controls))==3144
    it=iter(records)
    for arm in ARMS:
        for j,b in enumerate(batches):
            for i,k in b:
                r=next(it)
                assert (r["arm"],r["batch"],r["key"])==(arm,j,k)
                seq=p[i]+s[k]
                assert r["length"]==len(seq) and r["tokens"]==n.bind(seq)
                delta=pc.compare_logits(r["logits"])
                assert math.isfinite(delta)
                if k in controls:
                    assert not s[k]
                    controls[k][arm]=r["logits"]
                else:
                    assert s[k] and arm not in targeted[k]
                    targeted[k][arm]=delta
    assert all(all(a in x for a in ARMS) for x in events+list(controls.values()))
    return events,list(controls.values())


def contrast(data,ref="B",draws=10000):
    """E minus ref. Resample independent units, retaining all within-unit records."""
    import numpy as np
    diffs=np.array([[x["E"]-x[ref],int(x["E"]>0)-int(x[ref]>0)] for x in data])
    def grouped(field):
        labels,indices=np.unique([x[field] for x in data],return_inverse=True)
        totals=np.zeros((len(labels),3))
        np.add.at(totals,indices,np.column_stack((diffs,np.ones(len(data)))))
        rng=np.random.default_rng(42)
        samples=[]
        for j in range(0,draws,500):
            choices=rng.integers(0,len(labels),size=(min(500,draws-j),len(labels)))
            sums=totals[choices].sum(axis=1)
            samples.extend(sums[:,:2]/sums[:,2,None])
        intervals=np.quantile(samples,[.025,.975],axis=0).T.tolist()
        return dict(clusters=len(labels),margin_ci95=intervals[0],prefer_right_rate_ci95=intervals[1])
    return dict(events=len(data),mean_margin_change=mean(x["E"]-x[ref] for x in data),
                prefer_right_rate_change=float(diffs[:,1].mean()),
                to_right=sum(x["E"]>0>=x[ref] for x in data),
                from_right=sum(x[ref]>0>=x["E"] for x in data),
                increased=sum(x["E"]>x[ref] for x in data),
                decreased=sum(x["E"]<x[ref] for x in data),
                unchanged=sum(x["E"]==x[ref] for x in data),
                student=grouped("index"),current_question=grouped("current"),old_question=grouped("old"))


def summary(events,draws=10000):
    pairs=pc.paired(events,ARMS)
    same=[x for x in pairs if x["same_diagnosis"]]
    report=dict(n=len(events),people=len({x["index"] for x in events}),
                arms={a:pc.arm_stats(events,a) for a in ARMS},
                pairs=pc.pair_stats(pairs,ARMS),same_diagnosis=pc.pair_stats(same,ARMS),
                by_result={})
    for outcome in (False,True):
        data=[x for x in events if x["right"]==outcome]
        arms={a:dict(mean_margin=mean(x[a] for x in data),
                     prefer_right=sum(x[a]>0 for x in data),
                     prefer_wrong=sum(x[a]<0 for x in data),tie=sum(x[a]==0 for x in data))
              for a in ARMS}
        report["by_result"]["right" if outcome else "wrong"]=dict(n=len(data),arms=arms,
            E_minus={a:contrast(data,a,draws) for a in ARMS[:-1]})
    return report,pairs


def verify(out,job):
    assert __debug__ and job.name.endswith("_gpu")
    root=job.parent
    client=root/job.name[:-4]
    archive_receipt=archive.job_info(root,job)
    assert archive_receipt["updates"]==0
    plan=cli.read(client/"plan.json")
    weights=cli.manifest(root)
    assert plan["weights"]==weights==cli.read(client/"manifest.json")
    assert plan["entry"]==cli.sha(Path(cli.__file__))
    files=cli.public_files(root)
    files["manifest.json"]=client/"manifest.json"
    hashes={k:cli.sha(v) for k,v in files.items()}
    assert hashes==plan["files"]==cli.read(job/"config.json")["files"]
    folder=job/"result"
    done=cli.read(folder/"done.json")
    assert done==cli.read(client/"received.json")
    expected=dict(n=140,with_history=138,events=522,scored=3132,controls=12,empty=[21,116],
        arms=ARMS,base=n.BASE,parent=n.WEIGHT,dev=DEV,labels=n.LABELS,manifest=hashes["manifest.json"],
        checks={a:dict(sha=weights[a]["sha"],before=True,after=True,rows=524) for a in ARMS},
        api=0,updates=0,frozen=True,mode="full",seed=42,script=hashes["dev_readout.py"],
        files={k:cli.sha(folder/k) for k in ("tokens.json","scores.jsonl")})
    assert all(done[k]==v for k,v in expected.items())
    events,controls=replay(n.rows(cli.DEV),cli.read(folder/"tokens.json"),n.rows(folder/"scores.jsonl"))
    clear=[x for x in events if x["clear"]]
    assert len(clear)==281 and sum(x["right"] for x in clear)==175
    all_rows,pairs=summary(events)
    subgroup,subpairs=summary(clear)
    assert len(pairs)==38 and all_rows["same_diagnosis"]["n"]==18
    assert not any(x["matches_current"] for x in events)
    meta=dict(arms=ARMS,students=140,events=522,with_history=138,scored=3132,empty=[21,116],
        updates=0,api=0,parent=n.WEIGHT,weights=weights,archive=archive_receipt,
        method="事后固定题干前缀，读取下一词元对、错的 logit 差。不能代替自然首答或推断训练因果。",
        controls="空历史两人的公开输入末位 logits 只作流程检查，不参与历史评分。",
        limits="同秒不推时序，图像不可见，选择项删去。重复题干可能指向不同记录，全部保留。",
        clear_rule="卡内题号和题干均唯一、与当前不同，严格更早、无图、无额外截短。仍是定向读出。",
        stats="对减错为正计偏对，零单列。E 减参照，按事件等权。独立按学生、当前题、旧题分别整簇重采样，种子42，10000次，百分位区间，未作多重校正。异人配对数量含重复参与者。",
        flags={k:sum(x[k] for x in events) for k in ("same_time","ambiguous","image","stem_cut",
                    "matches_current","option_removed","clear")},all=all_rows,clear=subgroup,
        verifier=cli.sha(Path(__file__)))
    pc.csvout(out/"events.csv",events)
    pc.csvout(out/"pairs.csv",pairs)
    pc.csvout(out/"clear_pairs.csv",subpairs)
    n.write(out/"controls.json",controls)
    meta["files"]={k:cli.sha(out/k) for k in ("events.csv","pairs.csv","clear_pairs.csv","controls.json")}
    n.write(out/"verified.json",meta)
    for g in ("all","clear"):
        print(g,meta[g]["by_result"]["wrong"],flush=True)


if __name__=="__main__":
    target=Path(sys.argv[1])
    verify(target,target.parent/sys.argv[2])
