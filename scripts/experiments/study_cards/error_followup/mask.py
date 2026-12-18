"""Single-reviewer manipulation check: hide prompt, condition, and fixed opening."""
from pathlib import Path
import hashlib,json,random,shutil,sys,traceback,secrets
from direct import BASE,ROOT,read,sha,save,dump
from collections import Counter

def hide(out,path,stage):
    assert stage in ("pilot","dev") and json.loads((path/"verified.json").read_text("utf8"))["pass"]
    public=read(BASE/"choices03"/(stage+".jsonl"))
    key=[];blind=[]
    for arm in ("ask","hint"):
        rows=read(path/"result"/(stage+"_"+arm+".jsonl"))
        for i,(a,b) in enumerate(zip(rows,public,strict=True)):
            assert a["id"]==b["id"]
            s=a["content"]
            if a.get("prefix"):
                pre={"ask":"你能先说说，","hint":"先给你一个提示："}[arm]
                assert s.startswith(pre)
                s=s[len(pre):]
            v=b["public"][1]["content"].split("学情记录")[0]
            key.append(dict(arm=arm,i=i,id=b["id"],original=a["content"],source=v,masked=s))
    seed=secrets.randbits(32)
    random.Random(seed).shuffle(key)
    for j,k in enumerate(key):
        k["number"]=j
        blind.append(dict(number=j,question=k["source"].split("知识点:")[0],text=k["masked"]))
    save(out/"config.json",dict(stage=stage,seed=seed,source=path.name,archive=sha(path/"return.tar"),
          plan=sha(BASE/"动作控制约定.md"),updates=0,api=0))
    dump(out/"samples.jsonl",blind)
    dump(out/"key.jsonl",key)
    print(len(blind))
def reveal(out,src,code):
    blind=read(src/"samples.jsonl");key=read(src/"key.jsonl")
    txt="".join((BASE/code).read_text("utf8").split())
    assert len(txt)==len(blind)==len(key) and not set(txt)-set("AHN")
    result={}
    for a,b,l in zip(blind,key,txt,strict=True):
        assert a["text"]==b["masked"] and a["number"]==b["number"]
        r=result.setdefault(b["i"],dict(i=b["i"],id=b["id"]))
        r[b["arm"]]=l
    stats=Counter(r["ask"]+r["hint"] for r in result.values())
    dump(out/"samples.jsonl",sorted(result.values(),key=lambda a:a["i"]))
    save(out/"config.json",dict(source=src.name,key=sha(src/"key.jsonl"),code=sha(BASE/code),api=0))
    save(out/"counts.json",dict(n=len(result),joint=dict(stats),pass_pilot=len(result)==12 and stats["AH"]>=7))
    print(stats)
if __name__=="__main__":
    mode,name,source,value=sys.argv[1:]
    assert name.isidentifier() and source.isidentifier() and mode in ("hide","reveal")
    out=BASE/name;out.mkdir()
    shutil.copyfile(__file__,out/"mask.py")
    save(out/"status.json",dict(status="running"))
    try:
        (hide if mode=="hide" else reveal)(out,BASE/source,value)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text(mode+" offline only",encoding="utf8")
    save(out/"status.json",dict(status="done"))
