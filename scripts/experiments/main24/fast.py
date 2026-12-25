"""One cross-student experience screen. A screened suggestion never automatically becomes inherited."""
import copy
import re
import shutil
import sys
from pathlib import Path

from ..dk_joint42 import card,header,qid
from ..tutor_harness20.design import encode,tokenizer
from . import FIT,G,HERE,OLD,R,TEACHER,dump,lines,read,rows,sha,verify_plan

SOURCE = (5,8,11,12,16)
CASES = G/"experience01/sources.jsonl"
MATCHES = G/"targets/matches.jsonl"
POLICY = R/"经验筛选约定.md"
LOCKED = R/"experience01"
ORDER=("public","general","lesson")
NOTICE="\n备课提醒（勿复述）："
LESSON="借用旧题时，用题意说出新旧题共有或变化的一个条件，再请学生据此动手。把做法说成这次的建议，不把正误说成学生当时的思路、速度或掌握程度。"
GENERAL="请认真阅读当前题目和学情记录，结合学生情况安排这次辅导。回顾旧题时，注意内容准确，表达自然，提示清楚，语气友好，并让学生愿意继续独立思考。注意循序渐进。"
SHORT=(0,1,4,7)


def labels(text):
    return text.split("知识点: ")[1].splitlines()[0].split(", ")


def past(text):
    return re.fullmatch(r"\[(\d+)\]",text.splitlines()[0])[1]


def trigger(x):
    new=labels(header(x))
    return [past(h) for h in card(x)["可引用历史"]
            if h.endswith("结果: 正确") and qid(x)!=past(h) and len(new)>=2 and labels(h)[:2]==new[:2]]


def extend(public,extra):
    v=copy.deepcopy(public)
    assert len(v)==2 and v[0]["role"]=="system" and v[1]["role"]=="user"
    v[0]["content"]+=NOTICE+extra
    return v


def create():
    plan=verify_plan()
    fx=rows(FIT)
    match=rows(MATCHES)
    facts=rows(CASES)
    old=rows(OLD/"result/rollouts.jsonl")
    refs=[]
    for i in SOURCE:
        h=[x for x in facts if x["i"]==i]
        assert len(h)==1
        note=h[0]
        x,y=fx[i-1],old[i-1]
        assert x["id"]==note["id"]==y["id"] and qid(x)==note["q"]
        assert note["quote"] in y["response"] and note["kind"] in ("掌握","过程")
        refs.append(dict(note,old=[past(t) for t in card(x)["可引用历史"]],trigger=trigger(x)))
    families={f["cluster"] for f in refs}
    names={f["id"].split("|")[0] for f in refs}
    blacklist={i for v in refs for i in [*v["old"],v["q"]]}
    assert len(families)==len(names)==5
    data=[]
    review=[]
    assert not re.search(r"\d|\[|\]",LESSON+GENERAL)
    for i,(x,c) in enumerate(zip(fx,match,strict=True),1):
        assert x["id"]==c["id"]==plan["fit"][i-1] and qid(x)==c["q"]
        previous={past(t) for t in card(x)["可引用历史"]}
        hits=trigger(x)
        pub=x["public"]
        prompts=dict(public=pub,general=extend(pub,GENERAL) if hits else pub,
                     lesson=extend(pub,LESSON) if hits else pub)
        lengths={k:len(encode(v)) for k,v in prompts.items()}
        assert lengths["general"]==lengths["lesson"] and max(lengths.values())+192<=32768
        assert (not hits)==(prompts["public"]==prompts["general"]==prompts["lesson"])
        assert all(v[1]==pub[1] for v in prompts.values())
        assert not any(k in str(prompts) for k in ("参考反馈","模型原话","同人纠错","参考答案"))
        conflict=sorted((previous|{qid(x)})&blacklist)
        family=c["cluster"] in families
        cross=not family and not conflict and x["id"].split("|")[0] not in names
        data.append(dict(i=i,id=x["id"],prompts=prompts,active=bool(hits)))
        supported=[v["old"] for v in c["choices"] if v["success"]]
        review.append(dict(i=i,id=x["id"],q=qid(x),cluster=c["cluster"],source=i in SOURCE,
                         family=family,shared=conflict,cross=cross,triggered=bool(hits),hits=hits,
                         supported=supported,precision_hit=bool(set(hits)&set(supported)),
                         lengths=lengths,image="image_" in header(x)))
    assert len(data)==128 and len(set(x["q"] for x in review))==57
    assert sum(x["active"] for x in data)==87
    assert sum(x["cross"] for x in review)==104
    assert sum(x["triggered"] and x["cross"] for x in review)==74
    return data,review,refs


def lock(name):
    d=R/name
    d.mkdir()
    data,review,refs=create()
    for k,z in [("inputs",data),("review",review),("donors",refs)]:
        lines(d/(k+".jsonl"),z)
    meta=dict(policy=sha(POLICY),fit=sha(FIT),prior=sha(CASES),match=sha(MATCHES),plan=sha(R/"plan.json"),
              old=sha(OLD/"result/rollouts.jsonl"),code=sha(__file__),sources=list(SOURCE),
              inputs=sha(d/"inputs.jsonl"),review=sha(d/"review.jsonl"),donors=sha(d/"donors.jsonl"),
              n=128,triggered=87,cross=104,primary=74,api=0,dev=0,seed=42,cap=192,order=ORDER,
              smoke=[i+1 for i in SHORT],lesson=LESSON,general=GENERAL)
    dump(d/"locked.json",meta)
    print("locked",name,meta["n"],meta["triggered"],meta["primary"],flush=True)


def inputs(short):
    c=read(LOCKED/"locked.json")
    assert c["policy"]==sha(POLICY) and c["plan"]==sha(R/"plan.json")
    assert c["fit"]==sha(FIT) and c["prior"]==sha(CASES) and c["match"]==sha(MATCHES)
    for name in ("inputs","review","donors"):
        assert c[name]==sha(LOCKED/(name+".jsonl"))
    items=rows(LOCKED/"inputs.jsonl")
    assert list(ORDER)==c["order"] and c["lesson"]==LESSON and c["general"]==GENERAL
    assert [x["id"] for x in items]==read(R/"plan.json")["fit"]
    if short:
        items=[items[i] for i in SHORT]
        assert {x["active"] for x in items}=={False,True}
    return items


def parent():
    from .desk import verify_local
    done=[p for p in R.glob("deskequal_fit*") if (p/"verified.json").exists()]
    assert len(done)==1
    home=done[0]
    v=read(home/"verified.json")
    assert v["first_replayed"] and v["steps"]==32 and v["key"]=="equal"
    assert v["n"]==128 and v["dev"]==140 and v["opening_multiplier"]==1
    assert verify_local(home)["local"]=="equal"
    path=home/"result/adapter"
    assert sha(path/"adapter_model.safetensors")==v["student"]
    return path,v


def package(job,kind,smoke):
    assert kind=="fast"
    path,v=parent()
    p=job/"payload"
    p.mkdir(parents=True)
    shutil.copyfile(OLD/"payload/code.zip",p/"code.zip")
    shutil.copyfile(HERE/"fast_gpu.py",p/"fast_gpu.py")
    lines(p/"inputs.jsonl",inputs(smoke))
    b=dict(key=kind,smoke=smoke,model=path.as_posix(),weights=v["student"],
           config=sha(path/"adapter_config.json"),seed=42,teacher=TEACHER,lock=sha(LOCKED/"locked.json"),
           sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/"bind.json",b)
    return b


def scripts(job,kind):
    p=job/"payload"
    b=read(p/"bind.json")
    path,v=parent()
    assert b["key"]==kind=="fast" and b["weights"]==v["student"] and b["model"]==path.as_posix()
    assert b["config"]==sha(path/"adapter_config.json") and b["lock"]==sha(LOCKED/"locked.json")
    assert rows(p/"inputs.jsonl")==inputs(b["smoke"])
    assert sha(p/"code.zip")==sha(OLD/"payload/code.zip")
    return b,{"main.py":'import boot,runpy\nrunpy.run_path("payload/fast_gpu.py",run_name="__main__")\n'}


def verify(job):
    from .desk import verify_local
    cfg=verify_local(job)
    b,_=scripts(job,"fast")
    assert not cfg["train"] and b["smoke"]==cfg["smoke"]
    out=job/"result"
    done=read(out/"done.json")
    assert done["model"]==b["weights"] and done["unchanged"] and done["deterministic"]
    assert done["gradients"]==done["steps"]==0
    data=inputs(cfg["smoke"])
    n=4 if cfg["smoke"] else 128
    assert len(data)==done["n"]==n
    details={}
    for name in ORDER:
        path=out/(name+".jsonl")
        answers=rows(path)
        assert len(answers)==n
        for x,y in zip(data,answers,strict=True):
            assert x["id"]==y["id"] and x["i"]==y["i"] and x["active"]==y["active"]
            assert encode(x["prompts"][name])==y["prompt"]
            s=y["tokens"]
            assert len(s)<=192 and not set(s[:-1])&{151643,151645}
            assert not s or len(s)==192 or s[-1] in [151645,151643]
            assert tokenizer().decode(s,skip_special_tokens=True)==y["content"]
        details[name]=dict(n=n,sha=sha(path),empty=sum(not x["content"].strip() for x in answers),
                           cap=sum(len(x["tokens"])==192 for x in answers))
    for x,y,z in zip(*(rows(out/(name+".jsonl")) for name in ORDER),strict=True):
        if x["active"]:
            assert len(y["prompt"])==len(z["prompt"]) and y["prompt"]!=z["prompt"]
        else:
            assert x==y==z
    active=sum(x["active"] for x in data)
    assert done["actual"]==n+2*active
    stat=dict(model=b["weights"],n=n,active=active,generated=done["actual"],reuse=2*(n-active),
              checks=details,steps=0,api=0,gradients=0,fit=0,dev=0,lock=sha(LOCKED/"locked.json"),
              receipt=sha(job/"returned.json"),binding=sha(job/"bind.json"))
    if not (job/"verified.json").exists():
        dump(job/"verified.json",stat)
    assert stat==read(job/"verified.json")
    return stat


if __name__=="__main__":
    assert sys.argv[1]=="lock"
    lock(sys.argv[2])
