"""Replay exact GPU inputs, verify each probability and top ten, then report both panels."""
from collections import Counter
import math
from pathlib import Path
import sys

from . import archive_check as archive
from . import family_dispatch as deploy
from . import family_metrics as fm
from . import natural_probe_verify as nv
from . import probe_compare as pc

cli,f=deploy.cli,deploy.f
d,n=f.d,f.n


def verify_probability(r,labels):
    """Validate selected and top logits jointly, with the same full-vocabulary partition."""
    ids=[x["id"] for x in labels]
    assert len(r["logits"])==len(r["probs"])==len(ids)==83
    assert len(r["top_ids"])==len(r["top_logits"])==len(r["top_probs"])==10
    assert all(type(i) is int and 0<=i<f.VOCAB for i in r["top_ids"])
    assert len(set(r["top_ids"]))==10 and abs(r["prob_sum"]-1.)<1e-9
    normalizer=r["logsumexp"]
    assert math.isfinite(normalizer) and normalizer>=r["top_logits"][0]-1e-9
    seen={}
    for i,z,p in zip(ids+r["top_ids"],r["logits"]+r["top_logits"],r["probs"]+r["top_probs"],strict=True):
        assert math.isfinite(z) and 0<=p<=1 and z<=normalizer+1e-9
        assert math.isclose(p,math.exp(z-normalizer),rel_tol=1e-9,abs_tol=1e-250)
        assert seen.setdefault(i,(z,p))==(z,p)
    assert math.fsum(p for z,p in seen.values())<=1+1e-9
    assert sorted(seen,key=lambda i:(-seen[i][0],i))[:10]==r["top_ids"]
    num_equal=r["top_logits"].count(r["top_logits"][0])
    assert min(r["top_ties"],10)==num_equal and 1<=r["top_ties"]<=r["at_or_above_tenth"]<=f.VOCAB
    assert sum(z>=r["top_logits"][-1] for z,p in seen.values())<=r["at_or_above_tenth"]
    assert sum(z==r["top_logits"][0] for z,p in seen.values())<=r["top_ties"]


def expected(data,links):
    for task,arms in (("natural","S"),("dev",d.ARMS)):
        inputs=data[task]
        for arm in arms:
            for j,b in enumerate(inputs["batches"]):
                for h,k in b:
                    refs=links[h,k] if task=="natural" else [[int(h),int(k.split(".")[1]),arm]]
                    seq=inputs["prompts"][h]+inputs["suffixes"][k]
                    yield dict(task=task,adapter=arm,batch=j,chat=h,suffix=k,links=refs,
                               length=len(seq),tokens=n.bind(seq))


def replay(data,links,records,old,labels,names):
    """Align by arm, original batch, prompt hash, causal suffix, sequence length and link."""
    assert len(records)==4878 and len(old["natural"])==1734 and len(old["dev"])==3144
    prior={k:iter(v) for k,v in old.items()}
    observed=set()
    linked={"natural":{},"dev":{}}
    differences=[]
    for row,(r,anchor) in enumerate(zip(records,expected(data,links),strict=True),1):
        assert all(r[k]==v for k,v in anchor.items())
        verify_probability(r,labels)
        observed.update(r["top_ids"])
        task=r["task"]
        previous=next(prior[task])
        assert all(r[k]==previous[k] for k in ("length","tokens","batch"))
        if task=="natural":
            assert all(r[k]==previous[k] for k in ("chat","suffix","links"))
        else:
            assert r["adapter"]==previous["arm"] and r["suffix"]==previous["key"]
        before=previous["logits"]
        after=r["logits"][:2]
        if before!=after:
            differences.append(dict(row=row,task=task,links=r["links"],old=before,new=after,
                max_abs=max(abs(x-y) for x,y in zip(before,after,strict=True)),
                changed=fm.sign(pc.compare_logits(before))!=fm.sign(pc.compare_logits(after))))
        score=fm.readout(r,names)
        for key in r["links"]:
            assert tuple(key) not in linked[task]
            linked[task][tuple(key)]=dict(row=row,legacy_right_logit=before[0],
                legacy_wrong_logit=before[1],legacy_sign=fm.sign(pc.compare_logits(before)),**score)
    assert names=={str(i):deploy.decode(i) for i in observed}
    assert len(linked["natural"])==1800 and len(linked["dev"])==3144
    assert all(next(v,None) is None for v in prior.values())
    return linked,differences


def metadata(files):
    fit=n.rows(files["fit.jsonl"])
    dev=n.rows(files["dev.jsonl"])
    assert not {x["id"] for x in fit}&{x["id"] for x in dev}
    _,_,_,teachers=nv.inventory(files["fit.jsonl"])
    for (i,j),x in teachers.items():
        head=fit[i-1]["public"][1]["content"].split("学情记录\n")[0]
        x["same_time"]=x["same_second"]
        x["matches_current"]=n.extract(head.split("\n",1)[1])["stem"]==x["stem"]
        x["clear"]=x["unique"] and not any(x[t] for t in
            ("ambiguous","same_time","image","stem_cut","matches_current"))
    students,empty=d.inventory(dev)
    left=list(teachers.values())
    assert not {x["current"] for x in left}&{x["current"] for x in students}
    assert sum(x["clear"] for x in left)==214 and sum(x["clear"] for x in students)==281
    return dict(natural=left,dev=students),empty


def assemble(groups,empty,linked):
    controls=[]
    for i in empty:
        for a in d.ARMS:
            controls.append(dict(index=i,arm=a,**linked["dev"][i,0,a]))
    assert len(controls)==12
    for task,arms in (("natural",n.ARMS),("dev",d.ARMS)):
        rows=groups[task]
        assert len({pc.key(x) for x in rows})==len(rows)
        for x in rows:
            x["scores"]={a:linked[task][x["index"],x["pos"],a] for a in arms}
            x.update({a:x["scores"][a]["main"] for a in arms})
    return controls


def check_files(job):
    root=job.parent
    client=root/job.name[:-4]
    folder=job/"result"
    archive_record=archive.job_info(root,job)
    assert archive_record["updates"]==0
    files,spec,data,links=deploy.files_and_spec(root)
    deploy.require_previous(root,data)
    files["family_pin.json"]=client/"family_pin.json"
    assert cli.read(files["family_pin.json"])==spec
    plan=cli.read(client/"plan.json")
    assert cli.sha(Path(deploy.__file__))==plan["entry"]
    hashes={k:cli.sha(v) for k,v in files.items()}
    assert plan["files"]==hashes==cli.read(job/"config.json")["files"]
    done=cli.read(folder/"done.json")
    assert done==cli.read(client/"received.json")
    weights=cli.read(files["manifest.json"])
    checks={"dev_"+a:dict(sha=weights[a]["sha"],rows=524,unchanged=True) for a in d.ARMS}
    checks["natural_S"]=dict(sha=n.WEIGHT,rows=1734,unchanged=True)
    anchor=dict(students=dict(natural=128,dev=140),events=dict(natural=450,dev=522),
        scored=4932,rows=4878,controls=12,empty=[21,116],natural=n.ARMS,dev=d.ARMS,base=n.BASE,
        parent=n.WEIGHT,fit=n.FIT,public=d.DEV,labels=spec["labels"],vocab=f.VOCAB,tokenizer=f.TOKENIZER,
        signature=hashes["family_pin.json"],checks=checks,api=0,updates=0,frozen=True,seed=42,mode="full",
        normalization="float64",script=hashes["family_forward.py"],
        files={k:cli.sha(folder/k) for k in ("scores.jsonl","tokens.json","labels.json","top_labels.json")})
    assert all(done[k]==v for k,v in anchor.items())
    assert cli.read(folder/"labels.json")==spec["labels"]
    assert n.bind(cli.read(folder/"tokens.json"))==n.bind(data)==deploy.TOKEN_HASH
    return files,spec,data,links,archive_record,done,weights


def previous(root):
    return dict(natural=n.rows(root/"natural01_gpu/result/scores.jsonl"),
                dev=n.rows(root/"devRead01_gpu/result/scores.jsonl"))


def save_panel(out,prefix,events,pairs,clear_pairs):
    details=[]
    overview=[]
    for x in events:
        base={k:x[k] for k in ("index","id","current","old","pos","source","right","clear",
                                "same_time","image","ambiguous","stem_cut","unique","diagnosis")}
        for a,vals in x["scores"].items():
            details.append(dict(**base,arm=a,**vals))
        overview.append({k:v for k,v in x.items() if k!="scores"})
    for suffix,rows in (("readout",details),("events",overview),("pairs",pairs),("clear_pairs",clear_pairs)):
        pc.csvout(out/(prefix+"_"+suffix+".csv"),rows)


def verify(out,job):
    from . import family_report
    assert __debug__ and job.name.endswith("_gpu")
    files,spec,data,links,archive_record,done,weights=check_files(job)
    folder=job/"result"
    names=cli.read(folder/"top_labels.json")
    linked,differences=replay(data,links,n.rows(folder/"scores.jsonl"),
        previous(job.parent),spec["labels"],names)
    groups,empty=metadata(files)
    controls=assemble(groups,empty,linked)
    n.write(out/"controls.json",controls)
    n.write(out/"differences.json",differences)
    stats=dict(parent=n.WEIGHT,api=0,updates=0,archive=archive_record,weights=weights,
        receipt=done,verifier=cli.sha(Path(__file__)),metrics=cli.sha(Path(fm.__file__)),
        report=cli.sha(Path(family_report.__file__)),history_empty=empty,
        replay=dict(total=4878,different=len(differences),same=4878-len(differences),
            identical=not differences,max_abs=max((x["max_abs"] for x in differences),default=0),
            changed=sum(x["changed"] for x in differences),by_task=Counter(x["task"] for x in differences)),
        anchors=dict(natural=cli.sha(job.parent/"natural01_gpu/result/done.json"),
                     dev=cli.sha(job.parent/"devRead01_gpu/result/done.json")),
        cluster_seed=42,draws=10000)
    for task,arms in (("natural",n.ARMS),("dev",d.ARMS)):
        events=groups[task]
        report,pairs,clear_pairs=fm.panel(events,arms,task)
        stats[task]=report
        save_panel(out,task,events,pairs,clear_pairs)
        for key in ("all","clear"):
            wrong=report[key]["by_result"]["wrong"]
            print(task,key,wrong["n"],wrong["E_minus"]["B"],flush=True)
    with (out/"README.md").open("x",encoding="utf8") as target:
        target.write(family_report.render(stats,job.name))
    products=["README.md","controls.json","differences.json"]+[
        f"{panel}_{name}.csv" for panel in ("natural","dev")
        for name in ("events","readout","pairs","clear_pairs")]
    stats["files"]={k:cli.sha(out/k) for k in products}
    n.write(out/"verified.json",stats)
    print(stats["replay"],flush=True)


if __name__=="__main__":
    out=Path(sys.argv[1])
    verify(out,out.parent/sys.argv[2])
