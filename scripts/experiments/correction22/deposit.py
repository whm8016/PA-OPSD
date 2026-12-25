"""Content and identity checks spanning training, local probes, blinded reviews and the V9 supplement."""
from pathlib import Path
import sys,re,statistics
from . import R,SRC,ARMS,dump,sha,read,rows,hidden
from .evidence import Evidence
from .panel import get_plan
from .desk import verify_files,stamp
from .desk_receipt import local
from .cue import frozen as cue_inputs
from .readback import recover


def hash_list(e,files):
    for name,want in files.items():
        e.check(Path(name),want)


def gradients(e):
    v=e.get("positions01")
    assert v["steps"]==v["api"]==v["forward"]==0 and v["people"]==128 and v["events"]==512
    hash_list(e,v["source"])
    for k,h in v["files"].items():e.check(R/"positions01"/(k+".jsonl"),h)
    pair=rows(R/"positions01/mix.jsonl")
    ratios=[z["kl"]/z["ce_first"] for z in pair]
    assert len(pair)==19 and sum(x>1 for x in ratios)==18
    assert statistics.median(ratios)==v["mixed"]["first_ratio"]["median"]
    assert sum(x["kl"]>x["ce_all"] for x in pair)==9
    maps={}
    raw=e.get("demoaudit01")
    e.check(R/"demoaudit01/targets.jsonl",raw["raw"])
    backup=rows(R/"demoaudit01/targets.jsonl")
    assert len(backup)==128 and sum(x["prior"] for x in backup)==13
    from ..expert21 import engine,EOS
    for arm in ARMS:
        c=demo=original=none=0
        folder=R/(arm+"_fit02")
        f=folder/"result/rollouts.jsonl"
        e.check(f,read(folder/"returned.json")["files"]["result/rollouts.jsonl"])
        for i,(r,t) in enumerate(zip(rows(f),backup,strict=True)):
            assert (i,r["id"])==(t["i"],t["id"]) and r["i"]==i
            if r["ce"] is None:none+=1
            elif r["accepted"]:c+=1
            else:
                assert r["k"]==0 and r["gold"][-1]==EOS and engine().decode(r["gold"][:-1])==t["reply"]
                if t["prior"]:original+=1
                else:demo+=1
        maps[arm]=dict(edited=c,demo=demo,original=original,no_ce=none)
    assert [(x["edited"],x["demo"],x["original"],x["no_ce"]) for x in
            [maps["mix"],maps["ce"],maps["kl"]]]==[(19,97,12,0),(13,104,11,0),(0,0,0,128)]
    t=e.get("live02")
    prior=e.get("live01")
    for name in ("inputs","table"):
        for group in ("live01","live02"):
            assert t[name]==prior[name]
            e.check(R/group/(name+".jsonl"),t[name])
    loc=rows(R/"live02/table.jsonl")
    dist=[x["data"]["local"]["k"]-x["data"]["splice"]["k"] for x in loc if x.get("data")]
    assert len(dist)==22 and sum(x>0 for x in dist)==20 and statistics.median(dist)==11
    assert sum(bool(x.get("same")) for x in loc)==1
    assert sum(x["data"]["local"]["trained_with_reason"] for x in loc if x.get("data"))==0
    return dict(targets=maps,first_median=statistics.median(ratios),pairs=len(dist),later=20,median_lag=11)


def locked_study(e):
    source="cueplan01"
    planned=e.get(source)
    for key in ("batch","labels"):e.check(R/source/(key+".jsonl"),planned[key])
    xs,meta=cue_inputs(source)
    assert planned["eligible"]==sum(x["eligible"] for x in meta)==22
    assert len(xs)==128 and planned["batch"]==sha(R/source/"batch.jsonl")
    failed=R/"mathcheck_smoke51"
    log=read(failed/"exit.json")
    assert log["exit"] and not (failed/"verified.json").exists()
    e.check(failed/"exit.json")
    e.check(failed/"run.log",log["log"])
    e.check(failed/"payload/live_math_gpu.py",e.get("live01")["spec"]["code"]["live_math_gpu"])
    assert not (R/"experience_fit03/verified.json").exists()
    e.check(R/"experience_fit03/interrupted.json")
    return dict(anchors=len(xs),paired=22,unresolved=6)


def results(e,proof,display,check_qa=True):
    core=e.get(proof)
    assert core["program"]==sha(SRC/"desk_receipt.py")
    for name,w in core["jobs"].items():
        assert local(R/name)==w
        e.check(R/name/"review.json",w["verification"])
        e.get(name)
    assert len(core["jobs"])==13 and len(set(x["same_machine"] for x in core["jobs"].values()))==1
    e.check(R/proof/"public.jsonl",core["public"])
    e.check(R/proof/"logits.jsonl",core["scores"])
    for kind,path,key in (("probe","pairs.jsonl","pairs"),("revisit","margins.jsonl","rows"),
             ("relation","measured.jsonl","pairs"),("fallback","measured.jsonl","pairs"),
             ("mathcheck","measured.jsonl","row")):
        d=core["study"][kind]
        e.check(R/d/path,e.get(d)[key])
    for d,file in (("directions02","sha"),("cuts02","cases")):
        v=e.get(d)
        e.check(R/d/"cases.jsonl",v[file])
        hash_list(e,v["files"])
    assert e.get("cuts02")["actual_training_edits"]==48
    assert e.get("directions02")["max_error"]<1e-8
    page=e.get(display)
    assert not page["preview"] and page["people"]==128 and page["scored"]==22
    e.check(R/display/"只给关系.html",page["html"])
    e.check(SRC/"cueview.py",page["code"])
    e.check(SRC/"cueview.html",page["template"])
    cue=next(k for k in page["pins"] if k.startswith("cue_fit"))
    for k,h in page["pins"].items():e.check(R/k/"verified.json",h)
    for k in (cue.replace("_fit","_smoke"),cue):
        d=R/k;v=e.get(k)
        c=verify_files(d,True)
        assert c["uuid"]==next(iter(core["jobs"].values()))["same_machine"]
        assert v["steps"]==v["api"]==0 and v["anchors"]==(4 if c["smoke"] else 128)
        assert v["pairs"]==(3 if c["smoke"] else 22) and v["source"]==core["study"]["mathcheck"]
        for name,key in (("measured.jsonl","rows"),("run.log","log"),("returned.json","archive"),("payload/bind.json","bind")):
            e.check(d/name,v[key])
        assert sha(d/"verified.json")==read(d/"review.json")["summary"] and c["plan_hash"]==page["manifest"]
        assert read(d/"review.json")["validator"]==sha(SRC/"cue.py")
    if check_qa:
        q=Path(".codex_tmp/correction22_cueqa03/verified.json")
        e.check(q)
        assert not read(q)["preview"] and read(q)["document"]==page["html"] and not read(q)["errors"]
    return dict(group=core["study"],local_jobs=15,extra=cue,duplicate=core["inside_training_tolerance"])


def experience_read(e,check_qa=True):
    reader=e.get("localexp01")
    deck=R/reader["source"]
    assert reader["mode"]=="exp" and sha(deck/"lock.json")==reader["lock"]
    e.check(deck/"lock.json",reader["lock"])
    answers=recover(deck)
    active=e.get("expstep01")
    assert active["results"]==sha(R/"localexp01/verified.json") and active["n"]==128
    e.check(R/"expstep01/people.jsonl",active["people"])
    for f,h in active["program"].items():e.check(SRC/f,h)
    for k,d in answers.items():
        e.check(R/"localexp01"/(k+".jsonl"),reader["records"][k])
        stream=R/active["job"]/"result"/(k+".jsonl")
        e.check(stream,reader["answers"][k])
        assert len(d)==128 and [x["id"] for x in d]==get_plan()["fit"]
        for raw,a,z in zip(rows(stream),d,rows(R/"localexp01"/(k+".jsonl")),strict=True):
            assert raw["content"]==a["reply"]==z["reply"] and raw["id"]==a["id"]==z["id"]
            assert all(z[field]==val for field,val in a.items())
    site=e.get("examples01")
    e.check(R/"examples01/同题三答.html",site["html"])
    for k,h in site["inputs"].items():e.check(R/k/"verified.json",h)
    for k,h in site["program"].items():e.check(SRC/k,h)
    assert set(site["meta"]["exp"])==set(answers)
    if check_qa:
        q=Path(".codex_tmp/correction22_paired_qa01/verified.json")
        e.check(q)
        review=read(q)
        assert not review["errors"] and not review["technical"]
        assert sorted(x["answers"] for x in review["results"])==[384,384,560,560]
    return dict(all=384,distinct=read(deck/"lock.json")["answers"],
                improvement=reader["counts"]["all"]["comparisons"]["lesson-generic"]["target"])

def word(e):
    d=R/"delivery01"
    info=e.get("delivery01")
    check=read(d/"checked.json")
    e.check(d/"checked.json")
    assert info["prior_text_changes"]==check["changed"]==[]
    e.check(d/"before.docx",info["earlier"])
    e.check(d/"updated.docx",info["updated"])
    e.check(R/"研究路线增页.pdf",info["pdf"])
    assert info["range"]==[check["first"],check["last"]] and info["pages"]==check["pages"]
    for f in d.iterdir():
        if f.is_file():e.check(f)
    n=sum(t[0]=="title" for t in read(d/"section.json"))
    assert n==check["last"]-check["first"]+1
    return dict(extra=n,first=check["first"],last=check["last"],all=info["pages"],
                current_on_check=sha(Path(info["destination"]))==info["updated"])


def continuations(e):
    from . import grow, growread as gr
    d=e.get("growcheck01")
    assert d["plan"]==gr.PIN and d["segments"]==684 and d["pool"]==128
    assert d["not_targeted"]==106 and d["api"]==d["steps"]==d["forward"]==0
    e.check(gr.PLAN/"verified.json",gr.PIN)
    e.check(gr.PLAN/"paths.jsonl",e.get(gr.PLAN.name)["rows"])
    e.check(Path(gr.__file__),d["code"])
    e.check(grow.SPEC,d["protocol"])
    for f,h in grow.sources()["files"].items():e.check(SRC/f,h)
    deck=R/d["blind"]
    e.check(deck/"lock.json",d["lock"])
    assert sha(deck/"marked.jsonl")==read(deck/"lock.json")["marks"]
    for f in deck.rglob("*"):
        if f.is_file():e.check(f)
    folder=R/d["job"]
    earlier=R/d["job"].replace("_fit","_smoke")
    assert sha(folder/"verified.json")==d["summary"]
    for job,n in ((folder,128),(earlier,4)):
        v=e.get(job.name)
        info=verify_files(job,True)
        assert info["input_pin"]==gr.PIN and info["models"]==e.get(gr.PLAN.name)["models"]
        assert v["device"]==e.get(gr.PLAN.name)["device"] and v["forward"]==n
        assert v["steps"]==v["fit"]==v["api"]==v["dev"]==0
        assert sha(job/"verified.json")==read(job/"review.json")["summary"]
        for file,key in [("run.log","log"),("responses.jsonl","data"),("result/generated.jsonl","raw"),
                         ("returned.json","receipt"),("payload/bind.json","bind")]:
            e.check(job/file,v[key])
        e.check(job/"review.json")
        e.check(job/"result/done.json")
        e.check(job/"result/platform.json")
    e.check(R/"growcheck01/people.jsonl",d["people"])
    data=rows(R/"growcheck01/people.jsonl")
    masks,relations,pins=gr.bundle(folder)
    assert all(d[k]==v for k,v in pins.items())
    cards,marks=gr.read_mask(deck)
    assert marks==rows(deck/"marked.jsonl") and masks==cards and len(marks)==22
    lookup={m["i"]:z for m,z in zip(masks,marks,strict=True)}
    for x,r in zip(data,relations,strict=True):
        assert all(x[k]==v for k,v in r.items() if k!="answers")
        for arm,resp in r["answers"].items():
            y=x["answers"][arm]
            assert all(resp[k]==y[k] for k in resp)
            if x["i"] in lookup:
                j=x["index"][arm]
                a=lookup[x["i"]]
                assert y["mark"]==a["marks"][j] and y["why"]==a["reasons"][j]
                assert y["match"]==(y["first"]==x["new"])
            else:
                assert "mark" not in y and x["group"]=="none"
    focused=[x for x in data if x["group"]!="none"]
    assert d["stats"]["all"]==gr.stats(data,focused)
    return dict(people=len(data),paired=len(focused),segments=684,distinct=d["unique"],
                readings=d["stats"]["all"]["by"])

def old_preference(e,tag="preference01"):
    from .preference import compare
    info=e.get(tag)
    assert info["panel"]==128 and info["eligible"]==36 and info["scope"]=="old_drafts"
    assert info["api"]==info["steps"]==info["forward"]==0
    hash_list(e,info["files"])
    for label in ("probe_fit01","probe_fit51"):
        path=R/tag/(label+".jsonl")
        e.check(path,info["details"][label])
        items=rows(path)
        assert [x["i"] for x in items]==list(range(128))
        for col in ("first","step"):
            part=[x[col] for x in items if col in x]
            assert len(part)==36
            for old in ("teacher","generic","public"):
                a=compare([r[old] for r in part],[r["feedback"] for r in part])
                assert a==info["stats"][label][col][old]
                assert a["after"]==a["before"]+a["to_new"]-a["lost"]
    return {k:info["stats"][k]["step"]["teacher"] for k in info["stats"]}


def slot_log(e):
    from datetime import datetime
    entry=R/"slot00/blocked.json"
    e.check(entry)
    blocked=read(entry)
    assert blocked["entered_together"] is False and blocked["api"]==blocked["forward"]==blocked["steps"]==0
    for name,x in zip(("log","meta"),blocked["sha"],strict=True):e.check(R/blocked[name],x)
    slots={}
    for q in sorted(R.glob("slot*/queued.json")):
        folder=q.parent
        e.check(q)
        state=read(q)
        assert state["api"]==0 and state["update"] is False
        e.check(SRC/"slot.py",state["entry"])
        e.check(SRC/"desk.py",state["controller"])
        for f in folder.iterdir():
            if f.is_file():e.check(f)
        if (folder/"failed.json").exists():
            assert not (folder/"done.json").exists()
            continue
        a=read(folder/"acquired.json")
        b=read(folder/"done.json")
        job=state["args"][2]
        assert state["args"][1]=="run" and job==b["job"]==a["job"] and job not in slots
        assert a["card"][0]==state["device"] and int(a["card"][3])>=state["minimum"]
        assert b["steps"]==b["api"]==0 and b["forward"]==e.get(job)["forward"]
        e.check(R/job/"review.json",b["review"])
        timing=[datetime.fromisoformat(rec["at"]) for rec in
                (state,a,read(R/job/"local_launch.json"),read(R/job/"exit.json"),b)]
        assert timing==sorted(timing)
        slots[job]=dict(slot=folder.name,forward=b["forward"],helper=state["helper"])
    return slots

def run(mode,tag,*args):
    hidden()
    assert __debug__ and re.fullmatch(r"deposit\d+",tag)
    d=R/tag;d.mkdir()
    e=Evidence()
    e.check(Path(__file__))
    status=dict(positions=gradients(e),design=locked_study(e))
    if mode=="release":
        evidence,proof,display,tests=args
        assert all(k.isalnum() for k in args)
        ev=e.get(evidence)
        assert len(ev["jobs"])==8 and ev["ledger"]["calls"]==912 and ev["ledger"]["sealed"] is False
        assert all(t["n"]==140 for t in ev["dev"].values()) and len(ev["dev"])==4
        e.check(R/evidence/"files.json",ev["source"])
        hash_list(e,read(R/evidence/"files.json"))
        status.update(ledger=ev["ledger"],references=ev["links"],reports=word(e),
                    models=results(e,proof,display),experience=experience_read(e))
        from .permitted_check import check as check_references
        receipt=e.get("cardcheck01")
        deck=check_references(e)
        assert all(receipt[k]==v for k,v in deck.items())
        e.check(R/"cardcheck01/files.json",receipt["files"])
        hash_list(e,read(R/"cardcheck01/files.json"))
        status["history_options"]=deck["sensitivity"]["now"]
        detail=e.get("digitcheck01")
        assert detail["stats"]["all"]["values"]==e.get(next(k for k in detail["inputs"] if k.startswith("cue_fit")))["stats"]["all"]
        e.check(SRC/"digits.py",detail["program"])
        e.check(R/"数字和运算约定.md",detail["spec"])
        for k,h in detail["inputs"].items():e.check(R/k/"verified.json",h)
        for label in ("digitplan01","digitcheck01"):
            x=e.get(label)
            e.check(R/label/"people.jsonl",x["rows"])
            assert x["n"]==128 and x["steps"]==x["api"]==x["forward"]==0
        status["numeric"]=detail["stats"]["arithmetic"]["paths"]
        status["continuations"]=continuations(e)
        page=e.get("stepview01")
        e.check(R/"stepview01/同前文七种接法.html",page["html"])
        hash_list(e,page["inputs"])
        proofcard=e.get("stepqa01")
        e.check(SRC/"stepview_check.py",proofcard["test"])
        assert page["people"]==22 and page["clips"]==154
        assert proofcard["document"]==page["html"] and proofcard["source"]=="stepview01"
        assert [w["width"] for w in proofcard["results"]]==[390,1280]
        for check in proofcard["results"]:
            assert check["clips"]==154 and check["selected"]==22 and check["jumps"]==7 and not check["errors"]
            e.check(R/"stepqa01"/f"example{check['width']}.png",check["png"])
        status["viewer"]=dict(people=22,clips=154,widths=[390,1280])
        status["old_drafts"]=old_preference(e)
        status["slots"]=slot_log(e)
        assert len(status["slots"])>=7
        for n in ("test.log","exit.txt"):e.check(R/tests/n)
        assert int((R/tests/"exit.txt").read_text("utf-8-sig").strip())==0
        log=(R/tests/"test.log").read_text("utf-8-sig")
        status["tests"]=int(re.search(r"(\d+) passed in ",log)[1])
        assert status["tests"]>=254
        assert not re.search(r"[1-9]\d* (failed|skipped|xfailed|errors?)\b",log)
        for source in [*SRC.glob("*.py"),*SRC.glob("*.html"),*Path("tests").glob("*correction22*.py")]:
            e.check(source)
    else:assert mode=="prior" and not args
    dump(d/"files.json",dict(sorted(e.files.items())))
    meta=dict(mode=mode,at=stamp(),files=len(e.files),checksum=sha(d/"files.json"),api=0,steps=0,forward=0,**status)
    dump(d/"verified.json",meta)
    print(tag,mode,meta["files"],status["positions"],status.get("reports"))


if __name__=="__main__":
    run(*sys.argv[1:])
