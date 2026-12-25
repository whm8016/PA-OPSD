"""One AI review of every aligned draft-edit pair before it can supervise training."""
import sys,re,time,json
from pathlib import Path
from . import R,P,DK,rows,read,dump,sha,qid,header,card
from .edit import digest,evaluate,feedback
from .broker import response,request_key,CALLS
from ..expert21 import prompt
from ..tutor_loss20 import R as PRIOR

CHECKED=R/"checked"
REJECT={
    "I":"缺图或条件不足，不能指定对应关系或数量",
    "A":"给出至少一个小问的答案或选项",
    "M":"理由或修正动作有数学错误、条件错误或过度推断",
    "H":"历史依据不符或对以往步骤和错因作无据断言",
    "P":"保留前缀已有关键错误，或拼接后语义不通",
    "F":"没有可验证的错误，或只改变语气和句式",
    "V":"证据不足，保留未决",
    "D":"只见批评或重复问题，没有可用于引导的动作"
}

def path_for(t,v):
    return CHECKED/(digest([t["binding"],v["key"],v["reply"],v["outcome"]])+".json")

def judgment(t,v):
    o=v["outcome"]
    if o["decision"]!="candidate":
        return dict(accept=False,category=o["decision"],reason=o.get("reason",""))
    f=path_for(t,v)
    if not f.exists():return None
    j=read(f)
    assert j["key"]==v["key"] and j["binding"]==t["binding"] and j["response"]==v["reply"]
    assert j["outcome"]==digest(o) and j["accept"]==(j["category"]=="Y")
    return j

def decide(folder,verdicts):
    CHECKED.mkdir(exist_ok=True)
    tasks=read(folder/"tasks.json"); reviews=read(folder/"reviews.json")
    pending={str(t["i"]):(t,v) for t,v in zip(tasks,reviews,strict=True) if judgment(t,v) is None}
    assert set(pending)==set(verdicts), (sorted(pending),sorted(verdicts))
    for n,(t,v) in pending.items():
        key=verdicts[n]
        assert key in ({"Y"}|set(REJECT))
        assert response(v["key"],t)==v
        j=dict(accept=key=="Y",category=key,reason=REJECT.get(key,"依据、前文和纠正动作核查通过"),
            reviewer="Codex AI",time=time.time(),source=folder.relative_to(R).as_posix(),binding=t["binding"],
            key=v["key"],response=v["reply"],outcome=digest(v["outcome"]),i=t["i"])
        dump(path_for(t,v),j)
        assert judgment(t,v)==j
    print(folder.name,verdicts)

def show(folder):
    db=rows(P/"fit.jsonl")
    todo={}
    for t,v in zip(read(folder/"tasks.json"),read(folder/"reviews.json"),strict=True):
        i=t["i"]
        if judgment(t,v) is not None:continue
        x=db[i];assert x["id"]==t["id"]
        o=v["outcome"];e=o["edit"]
        hist=["%s%s %s"%(h.splitlines()[0],h[-2:],h.splitlines()[1].replace("$$","")[:65]) for h in card(x)["可引用历史"]]
        s=header(x).split("知识点:")[0].replace("$$","").replace("\n"," ")
        todo[i]=dict(q=s,hist=hist,quote=e["quote"]["quote"],why=e["why"],corrected=e["text"],
                     source=t["draft"]["content"][:min(len(t["draft"]["content"]),e["quote"]["chars"][1]+60)])
    print(folder.relative_to(R).as_posix(),json.dumps(todo,ensure_ascii=False))

def answers(tasks,reviews,db):
    results=[]
    for t,v in zip(tasks,reviews,strict=True):
        assert request_key(t)==v["key"]
        assert response(v["key"],t)==v
        a=judgment(t,v)
        if a is None:return None
        e=v["outcome"]["edit"] if a["accept"] else None
        x=db[t["i"]]
        assert t["id"]==x["id"] and t["public_sha"]==digest(x["public"])
        results.append(dict(binding=t["binding"],review=v["key"],accepted=bool(e),category=a["category"],
              edit=e,teacher=prompt(feedback(x,e)),check=sha(path_for(t,v)) if v["outcome"]["decision"]=="candidate" else None))
    return results

def pending():
    found=0
    for p in sorted(R.glob("*/live/*/reviews.json")):
        if (p.parent/"reply.json").exists():continue
        found+=1;show(p.parent)
    if not found:print("no pending batch")
if __name__=="__main__":
    if sys.argv[1]=="pending":pending()
    elif sys.argv[1]=="show":show(R/sys.argv[2])
    elif sys.argv[1]=="decide":
        for k in range(2,len(sys.argv),2):
            decide(R/sys.argv[k],{m[:-1]:m[-1] for m in sys.argv[k+1].split(",")})
