"""One cross-question revision from frozen public drafts. This module never reads development answers."""
from collections import Counter
from itertools import product
from pathlib import Path
import re, sys
from . import R, P, DK, BASE, SRC, UUID, qid, card, header, read, rows, sha, lines, dump, hidden
from .panel import get_plan, common, bind
from .launch import run
from ..education21.probe import draft_source, distinct, OBS, DRAFT
from ..tutor_evolve20.lesson import prompt, engine, encode

HISTORY = R/"audit92_01/read.jsonl"
PROTOCOL = R/"经验约定.md"
COLS = ("public","generic","lesson")
INTRO = "\n备课时再检查一步\n"
NOTES = {
    "division": "先认清所求量。用除数乘商再加余数还原被除数，验算余数是否比除数小。",
    "altitude": "先问已知什么、要求什么。面积要用底乘对应的高，找不到垂直关系就请学生指认。",
    "change": "先分开写出两种情况下的数量关系，再问哪一项没变、哪一项变了、相差多少。",
    "state": "把旧题的题号和作答结果逐条配对。做错的只能说练习过，不能说当时答对了。",
    "process": "做对过只能说明那次结果正确。没有过程记录，就不推测当时的方法、速度或熟练程度。",
}
# The process examples were read in the earlier frozen 92-row audit, including the exact original quotes.
PROCESS={9,12,15,28,33,47,65,72,101,105}
FACTS={2,45}
def generic():
    options=product(
        ["请再读一遍题目，","先仔细读题，","请仔细读题，","先仔细读一遍题目，","仔细读题，","先读题，"],
        ["弄清已知条件和问题。","弄清楚已知条件和问题。","明确已知条件和要求。","理解题意。","理解题意和要求。","找出已知条件。"],
        ["用简洁的提问引导学生思考，","再用简洁的提问引导学生思考，","接着引导学生思考，","再提一个简短的问题，","再给一点提示，"],
        ["让他试一试。","让学生自己尝试。","让学生自己试一试。","让他自己试。","让学生试着说说下一步。",
         "鼓励学生自己想一想，试着用自己的话说出下一步。",
         "鼓励学生说说自己的想法，再让他自己试着完成下一步。",
         "请学生用自己的话说一说想法，鼓励他自己试着完成下一步。"])
    choice={}
    for v in options:
        t="".join(v)
        choice.setdefault(len(encode(INTRO+t)),t)
    return choice

def topic(stem):
    stem=stem.replace("$","")
    if re.search(r"余数|商\d+余",stem): return "division"
    if "平行四边形" in stem and "木框" not in stem and re.search("面积|垂直",stem):return "altitude"
    if re.search(r"将减数|反而比|如果每位.*还差.*还差",stem):return "change"
    return None

def route(stem,results):
    assert results and set(results)<={"正确","错误"}
    return topic(stem) or ("state" if "错误" in results else "process")

def add(messages,s):
    assert len(messages)==2 and messages[1]["role"]=="user" and INTRO not in messages[1]["content"]
    return [messages[0],dict(messages[1],content=messages[1]["content"]+INTRO+s)]

def student(z):
    return z["id"].split("||")[0]

def disjoint(x,y):
    return distinct(x,y) and student(x)!=student(y)

def eligible(target,category,pool):
    # Use the target's identifiers only to exclude donors. No access to its own outcome or draft.
    accepted=[]
    for donor in pool:
        if not disjoint(target,donor): continue
        if category in donor["failures"] and all(disjoint(donor,y) for y in accepted):
            accepted.append(donor)
    return [z["i"] for z in accepted]

def donors(raw,fit):
    prev=rows(R/"probe.jsonl")
    other={t["i"]:t for t in rows(HISTORY)}
    public=rows(DRAFT)
    assert len(other)==92 and set(other)=={a["i"] for a in prev if not a["accepted"]}
    result=[]
    for r,x,w,y in zip(raw,fit,prev,public,strict=True):
        i=r["i"]
        assert x["id"]==w["id"]==r["id"]==y["id"] and w["old"]==y["tokens"]
        assert prompt(x["public"])==y["prompt"] and qid(x)==r["q"]
        z={k:r[k] for k in ("i","id","q","cluster","static","template")}
        history=other.get(i)
        z["failures"]={}
        # The omitted remainder in draft 97 is restored on the next line. Do not propagate it.
        if r["bad"] and i!=97:
            field=topic(header(x).split("知识点:")[0].split("\nA:")[0])
            if field:
                assert r["phrase"] in y["content"]
                z["failures"][field]=dict(quote=r["phrase"],why=r["evidence"],source="observed02")
        if i in PROCESS|FACTS:
            assert history["code"]=="H" and history["quote"] in y["content"]
            z["failures"]["process" if i in PROCESS else "state"]=dict(quote=history["quote"],why=history["why"],source="audit92")
        if w.get("kind")=="wrong_result":
            assert w["accepted"] and "错误" in w["reason"]
            phrase=w["eligible"][0]["quote"]["quote"]
            assert phrase in y["content"]
            z["failures"]["state"]=dict(quote=phrase,why=w["reason"],source="audit36")
        result.append(z)
    return result

def assign(target,x,bank,choices):
    assert x["id"]==target["id"]
    # No hidden answer, model error status or student-specific response feeds into the trigger.
    stem=header(x).split("知识点:")[0].split("\nA:")[0]
    results=[h.split("结果: ")[-1].strip() for h in card(x)["可引用历史"]]
    key=route(stem,results)
    evidence=eligible(target,key,bank)
    note=NOTES[key]
    assert not re.search(r"[0-9\[\]]",note)
    control=choices[len(encode(INTRO+note))]
    active=len(evidence)>=2
    priv=x["teacher"]
    assert priv[1]["content"].startswith(x["public"][1]["content"])
    messages=dict(public=x["public"],generic=add(priv,control),lesson=add(priv,note if active else control))
    lengths={k:len(prompt(v)) for k,v in messages.items()}
    assert lengths["generic"]==lengths["lesson"] and lengths["lesson"]+192<=32768
    assert (messages["generic"]!=messages["lesson"])==active
    rec=dict(i=target["i"],id=x["id"],q=target["q"],route=key,results=results,sources=evidence,
             active=active,lengths=lengths,control=control,lesson=note if active else control,image="image_" in stem)
    tx={k:dict(public=messages[k],id=x["id"],prediction=x["prediction"]) for k in COLS}
    return rec,tx

def build():
    plan=get_plan()
    raw=draft_source()
    fit=rows(P/"fit.jsonl")
    bank=donors(raw,fit)
    assert [x["id"] for x in bank]==plan["fit"] and len({student(x) for x in bank})==128
    choices=generic()
    recs=[]; tasks={k:[] for k in COLS}
    for target,x in zip(bank,fit,strict=True):
        bare={k:v for k,v in target.items() if k!="failures"}
        rec,tx=assign(bare,x,bank,choices)
        for idx in rec["sources"]:
            assert disjoint(target,bank[idx]) and rec["route"] in bank[idx]["failures"]
        ablate=[v if disjoint(target,v) else dict(v,failures={}) for v in bank]
        assert assign(bare,x,ablate,choices)==(rec,tx)
        for k in COLS:tasks[k].append(tx[k])
        recs.append(rec)
    return bank,recs,tasks

def snapshot(tag):
    folder=R/tag
    folder.mkdir()
    bank,rec,tasks=build()
    lines(folder/"donors.jsonl",bank)
    lines(folder/"routing.jsonl",rec)
    for k,v in tasks.items(): lines(folder/(k+".jsonl"),v)
    stats={k:dict(n=sum(z["route"]==k for z in rec),active=sum(z["active"] and z["route"]==k for z in rec),
            donors=sum(k in x["failures"] for x in bank)) for k in NOTES}
    m=dict(sources={str(p):sha(p) for p in (OBS,DRAFT,HISTORY,R/"probe.jsonl",PROTOCOL,Path(__file__))},
       outputs={f.name:sha(f) for f in folder.glob("*.jsonl")},stats=stats,fit=0,planned=128,
       lengths_equal=True,exclusion_verified=True,learners=128,questions=len(set(z["q"] for z in bank)),
       images=sum(z["image"] for z in rec),active=sum(z["active"] for z in rec),api=0)
    dump(folder/"verified.json",m)
    print(tag,stats,m["active"],m["images"],flush=True)

def from_snapshot(source):
    d=R/source
    audit=read(d/"verified.json")
    assert all(sha(d/p)==v for p,v in audit["outputs"].items())
    assert all(sha(Path(p))==v for p,v in audit["sources"].items())
    return d

def package(job,smoke,source):
    d=from_snapshot(source)
    p=common(job)
    gpu=(P/"gpu.py").read_text("utf8")
    assert gpu.count("arm = cfg")==1 and "max_new_tokens" not in gpu
    # The same generator as the original paired study. No train path and no remote source bank.
    head=gpu.split("arm = cfg")[0]
    tail='''arm=cfg["arm"]
smoke=cfg["smoke"]
n=0
norms={}
assert arm=="experience"
torch.use_deterministic_algorithms(True)
for p in params: p.requires_grad_(False)
assert not any(p.requires_grad for p in net.parameters())
for cond in ("public","generic","lesson"):
    people=read(cond)
    assert len(people)==(4 if smoke else 128)
    gen(people,cond,12)
for p in params: p.requires_grad_(True)
assert not any(p.grad is not None for p in net.parameters())
warm.audit(net,parent,initial=True)
'''
    full=head+tail+"done = dict("+gpu.split("done = dict(")[1]
    assert "import learn" not in full and "train(" not in full
    (p/"gpu.py").write_bytes(full.encode("utf8"))
    for k in COLS:
        data=rows(d/(k+".jsonl"))
        lines(p/(k+".jsonl"),[data[i] for i in [0,2,6,9]] if smoke else data)
    return bind(p,arm="experience",uuid=UUID,smoke=smoke,source=source,origin=sha(d/"verified.json"))

def validate(job):
    d=job/"payload"
    c=read(d/"bind.json")
    origin=from_snapshot(c["source"])
    assert sha(origin/"verified.json")==c["origin"]
    assert c["parent"]==BASE and c["arm"]=="experience"
    assert all(sha(d/k)==h for k,h in c["sha"].items())
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and ret["archive"]==sha(job/"return.tar")
    assert all(sha(job/f)==h for f,h in ret["files"].items())
    done=read(job/"result/done.json")
    assert done["steps"]==0 and done["teacher"]==BASE and done["seed"]==42
    n=4 if c["smoke"] else 128
    indices=[0,2,6,9] if c["smoke"] else list(range(n))
    checks={}
    for k in COLS:
        raw=rows(origin/(k+".jsonl"))
        tasks=rows(d/(k+".jsonl"))
        assert tasks==[raw[i] for i in indices]
        path=job/"result"/(k+".jsonl")
        out=rows(path)
        assert len(out)==n
        for x,y in zip(tasks,out,strict=True):
            assert (x["id"],x["prediction"],prompt(x["public"]))==(y["id"],y["prediction"],y["prompt"])
            assert engine().decode(y["tokens"],skip_special_tokens=True)==y["content"]
            assert len(y["tokens"])<=192
        checks[k]=dict(n=n,sha=sha(path),empty=sum(not y["content"].strip() for y in out),
            capped=sum(len(y["tokens"])==192 and y["tokens"][-1] not in (151643,151645) for y in out))
    base=rows(DRAFT)
    same=sum(z["tokens"]==y["tokens"] for z,y in zip([base[i] for i in indices],rows(job/"result/public.jsonl"),strict=True))
    record=dict(steps=0,api=0,fit=0,forward=n,dev=0,parent=BASE,seconds=done["seconds"],bind=sha(d/"bind.json"),
          checks=checks,public_same_as_previous=same,prior=sha(DRAFT),source=c["source"],uuid=c["uuid"])
    dump(job/"verified.json",record)
    print(job.name,record,flush=True)
    return record

def dispatch(name,source):
    assert re.fullmatch("experience_(smoke|fit)[0-9]+",name)
    folder=R/name;sm="smoke" in name
    c=read(folder/"payload/bind.json") if folder.exists() else package(folder,sm,source)
    assert c["origin"]==sha(from_snapshot(source)/"verified.json") and c["uuid"]==UUID
    if not sm:
        technical=R/name.replace("_fit","_smoke")
        v=read(technical/"verified.json")
        p=read(technical/"payload/bind.json")
        assert v["forward"]==4 and v["steps"]==0 and v["uuid"]==UUID and c["origin"]==p["origin"]
        assert all(p["sha"][f]==c["sha"][f] for f in ("gpu.py","code.zip"))
        assert all(sha(technical/f)==h for f,h in read(technical/"returned.json")["files"].items())
    run(folder,4500)
    validate(folder)

if __name__=="__main__":
    hidden()
    mode,source,*tags=sys.argv[1:]
    if mode=="snapshot":snapshot(source)
    elif mode=="run":
        for name in tags:dispatch(name,source)
    else:raise ValueError(mode)
