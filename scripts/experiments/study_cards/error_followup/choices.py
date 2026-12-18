"""Freeze potential teaching actions. No response text or reference labels enter assignment."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import hashlib,sys,shutil,traceback,json,re
import numpy as np
from direct import BASE,ROOT,SRC,read,sha,save,dump

ORIG=ROOT/"grounded_opd_bupt_20261215_r1"
INPUT=ORIG/"panel01/inputs"
PLAN=BASE/"两种帮助程度约定.md"
PROMPTS={
    "ask":"先不告诉学生关键关系，请学生自己找出当前这一步的关键数量关系或判断依据。",
    "hint":"先明说一条关键关系或判断依据，再请学生用它完成下一小步。"}
def install(row,arm):
    system,user=row["public"]
    assert user["content"].endswith("请直接写教学反馈。")
    instruction=("本次只推进一步。"+PROMPTS[arm]+"若引用旧题，核对那道题的正误和与本题的联系，旧题做错不能当作成功例子。最后只问一个具体问题。")
    text=user["content"][:-len("请直接写教学反馈。")]+instruction+"\n请直接写教学反馈。"
    return dict(row,public=[system,dict(user,content=text)])

def inputs(out):
    def together(k):
        return sum((read(SRC/f/(k+".jsonl")) for f in ("inventory01","replica01")),[])
    users=together("samples")
    events=together("events")
    y=np.array([r["y"] for r in together("labels")])
    items={r["q"]:r for r in read(BASE/"routes01/items.jsonl")}
    paths={q:set(a["paths"]) for q,a in items.items()}
    parents={q:{s.rsplit(" > ",1)[0] for s in p if len(s.split(" > "))>=4} for q,p in paths.items()}
    @lru_cache(maxsize=200000)
    def sim(q,h):
        if paths[q]&paths[h]:return 1.
        if parents[q]&parents[h]:return .5
        return 0.
    hist=defaultdict(list)
    for j,r in enumerate(events):
        assert r["i"]==j and items[r["q"]]["cluster"]
        if r["first"]:hist[r["u"]].append(r)
    def summary(u,q,t):
        valid=[r for r in hist[u] if r["t"]<t and items[r["q"]]["cluster"]!=items[q]["cluster"]]
        if not valid:return dict(total=.75,weight=0.,success=0.,batches=[],n=0)
        times={};g={}
        for r in valid:
            slot=times.setdefault(r["t"],[0,0])
            slot[0]+=int(y[r["i"]]);slot[1]+=1
            w=sim(q,r["q"])
            if w:g.setdefault(r["t"],[]).append((r["i"],w))
        tail=[]
        for tm in sorted(g)[-5:]:
            b=g[tm]
            tail.append(dict(t=tm,ids=[i for i,w in b],w=max(w for i,w in b),
                       rate=sum(int(y[i])*w for i,w in b)/sum(w for i,w in b)))
        return dict(total=sum(k/n for k,n in times.values())/len(times),n=len(times),batches=tail,
                   weight=sum(a["w"] for a in tail),success=sum(a["w"]*a["rate"] for a in tail))
    manifest=json.loads((INPUT/"manifest.json").read_text("utf8"))
    public={}
    for name in ("sft420","dev"):
        f=INPUT/(name+".jsonl")
        assert sha(f)==manifest["hashes"][name]
        for r in read(f):
            public[r["id"]]={k:r[k] for k in ("id","public","prediction")}
    train=sorted(users[:420],key=lambda p:hashlib.sha256(("1218/"+p["id"]).encode()).digest())[:12]
    for stage,people in (("pilot",train),("dev",users[560:])):
        data=[];pool=[]
        for p in people:
            row=public[p["id"]]
            u,q,t=p["u"],p["current"],p["time"]
            text=row["public"][1]["content"]
            assert text.startswith("当前题\n["+q+"]") and "时间: "+t in text and "预测诊断："+row["prediction"] in text
            card=json.loads(text.split("学情记录\n")[1].split("\n预测诊断")[0])
            audit=[]
            for z in card["可引用历史"]:
                old=z.splitlines()[0][1:-1]
                tm=z.split("时间: ")[-1].splitlines()[0]
                sign=int(z.endswith("结果: 正确"))
                assert z.endswith(("结果: 正确","结果: 错误")) and tm<t
                assert any(a["q"]==old and a["t"]==tm and y[a["i"]]==sign for a in events[199*(u-1):199*u])
                audit.append(dict(q=old,t=tm,y=sign,match=sim(q,old)))
            current=summary(u,q,t);other=current;donor=None
            if current["weight"]>0:
                candidates=[]
                for v in range(1,421):
                    if v==u:continue
                    s=summary(v,q,t)
                    if not s["weight"]:continue
                    key=(abs(s["weight"]-current["weight"]),abs(s["total"]-current["total"]),v)
                    candidates.append((key,s))
                if candidates:
                    key,other=min(candidates,key=lambda r:r[0]);donor=key[-1]
            risk=lambda a:(2*current["total"]+a["success"])/(2+a["weight"])
            probs=dict(total=current["total"],own=risk(current),other=risk(other))
            choice={k:"ask" if x>=.75 else "hint" for k,x in probs.items()}
            data.append(dict(u=u,id=p["id"],q=q,t=t,card=audit,prediction=row["prediction"],current=current,
                             donor=donor,donor_state=other if donor else None,score=probs,choice=choice))
            pool.append(row)
        dump(out/(stage+"_policy.jsonl"),data)
        dump(out/(stage+".jsonl"),pool)
        for arm in PROMPTS:dump(out/(stage+"_"+arm+".jsonl"),[install(a,arm) for a in pool])
        summary0=dict(n=len(data),unique=len({a["q"] for a in data}),visible_same=sum(any(b["match"]==1 for b in a["card"]) for a in data),
            visible_family=sum(any(b["match"] for b in a["card"]) for a in data),
            past_family=sum(a["current"]["weight"]>0 for a in data),donors=sum(a["donor"]!=None for a in data),
            choices={k:dict(Counter(a["choice"][k] for a in data)) for k in probs},
            differs={k:sum(a["choice"][k]!=a["choice"]["own"] for a in data) for k in ("total","other")})
        save(out/(stage+"_stats.json"),summary0)
        print(stage,summary0)
    dump(out/"samples.jsonl",train+users[560:])
    save(out/"config.json",dict(seed=1218,prompts=PROMPTS,plan=sha(PLAN),updates=0,api=0,
        sources={str(f.relative_to(ROOT)):sha(f) for f in [BASE/"routes01/items.jsonl",INPUT/"manifest.json"]+
        [SRC/g/(k+".jsonl") for k in ("events","labels","samples") for g in ("inventory01","replica01")]},
        files={f.name:sha(f) for f in out.glob("*.jsonl")}))
if __name__=="__main__":
    assert sys.argv[1].isidentifier() and __debug__
    out=BASE/sys.argv[1];out.mkdir(exist_ok=False)
    for f in ("choices.py","direct.py","pilot.py"):shutil.copyfile(Path(__file__).with_name(f),out/f)
    save(out/"status.json",dict(status="running"))
    try:inputs(out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Inputs only. API 0.",encoding="utf8")
    save(out/"status.json",dict(status="done"))
