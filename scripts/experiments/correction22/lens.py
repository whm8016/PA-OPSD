"""Reproducible local visualisation of old fixed-prefix derivatives (never invokes a model)."""
import json,re,sys
import torch
from safetensors.torch import load_file
from pathlib import Path
from collections import Counter
from . import R,read,rows,sha,dump,hidden
from .panel import engine,get_plan,NOTE
from .directions import CONDITIONS,METHODS,EPS,sign,population


def assemble(src):
    data=read(src/"verified.json")
    assert data["from_panel"]==128 and data["api"]==data["dev"]==data["steps"]==0
    assert data["sha"]==sha(src/"cases.jsonl") and all(sha(Path(p))==v for p,v in data["files"].items())
    assert data["eps"]==EPS and data["max_error"]<1e-10
    items=[x for x in rows(src/"cases.jsonl") if x["test"]=="action"]
    assert population(items)==data["stats"]["action"] and len(items)==36
    tok=engine()
    capture=R/"probe_fit01/payload/probe.jsonl"
    tasks=rows(capture)
    assert [x["id"] for x in tasks]==get_plan()["fit"] and sum(x["accepted"] for x in tasks)==len(items)
    torch.set_num_threads(1)
    tensors=load_file(str(R/"probe_fit01/result/decisions.safetensors"),device="cpu")
    result=[]
    for row in items:
        z=tasks[row["i"]]
        act,=[e for e in z["eligible"] if e["name"]=="action"]
        p=act["k"]
        assert z["accepted"] and p==row["k"] and z["old"][p]==act["b"][0]==row["b"]!=row["a"]==act["a"][0]
        assert tok.decode([row["a"]])==row["new"] and tok.decode([row["b"]])==row["old"]
        prefix=tok.decode(z["old"][:p])
        old=tok.decode(z["old"],skip_special_tokens=True)
        new=tok.decode(z["old"][:p]+act["a"])
        assert old.startswith(prefix+row["old"]) and new.startswith(prefix+row["new"])
        assert act["quote"]["quote"] in old and len(act["a"])==row["length"]
        prompt=z["public"][1]["content"]
        assert all(z[name][1]["content"].startswith(prompt) for name in CONDITIONS)
        assert z["feedback"][1]["content"].endswith(z["reason"])
        assert NOTE in z["generic"][1]["content"]
        context=dict(teacher="",generic=z["generic"][1]["content"].split(NOTE)[-1],feedback=z["reason"])
        for c in CONDITIONS:
            r=row["per"][c]
            score=tensors[f'{row["i"]}_action_{c}']
            assert int((score>score[row["a"]]).sum())+1==r["q"]["rank_new"]
            r["q"]["rank_old"]=int((score>score[row["b"]]).sum())+1
            for name in METHODS:
                m=r["measures"][name]
                assert abs((m["gain"]+r["ce"])*.5-m["mix"])<1e-13
                assert m["matched"] is not None and m["norm"]>EPS
                ratio=r["measures"]["forward"]["norm"]/m["norm"]
                assert abs((m["gain"]*ratio+r["ce"])*.5-m["matched"])<1e-13
            assert r["p"]==row["per"]["teacher"]["p"]
            assert abs(r["ce"]-(1-r["p"]["new"]+r["p"]["old"])/row["length"])<1e-13
            assert r["measures"]["reverse"]["value"]>=-EPS
        result.append(dict(**row,prefix=prefix,original=old[len(prefix)+len(row["old"]):],
                 revised=new[len(prefix)+len(row["new"]):],question=prompt.split("知识点:")[0].strip(),
                 quote=act["quote"]["quote"],interval=act["quote"]["tokens"],context=context))
    return result


def generate(tag,source):
    assert re.fullmatch("lens[0-9]+",tag) and re.fullmatch("directions[0-9]+",source)
    folder=R/tag
    folder.mkdir()
    path=R/source
    data=assemble(path)
    template=Path(__file__).with_name("lens.html")
    html=template.read_text("utf8")
    assert html.count("@@ITEMS@@")==1
    content=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    content=content.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    out=folder/"一个词的三种方向.html"
    out.write_text(html.replace("@@ITEMS@@",content),encoding="utf8",newline="\n")
    samples={}
    for name in CONDITIONS:
        rows_c=[x["per"][name] for x in data]
        samples[name]=dict(tied=sum(abs(x["q"]["margin"])<=EPS for x in rows_c),
           strictly_first=sum(x["q"]["rank_new"]==1 and x["q"]["ties"]==1 for x in rows_c),
           differ=sum(sign(x["measures"]["forward"]["gain"])!=sign(x["measures"]["reverse"]["gain"]) for x in rows_c),
           q_new_lower=sum(x["q"]["new"]<x["p"]["new"] for x in rows_c),
           still_moves=sum(x["q"]["new"]<x["p"]["new"] and x["measures"]["forward"]["gain"]>EPS for x in rows_c))
    dump(folder/"verified.json",dict(html=sha(out),script=sha(Path(__file__)),template=sha(template),
            source=sha(path/"verified.json"),cases=sha(path/"cases.jsonl"),count=len(data),api=0,steps=0,stats=samples,
            old=dict(Counter(x["old"] for x in data)),new=dict(Counter(x["new"] for x in data))))
    print(len(data),samples)


if __name__=="__main__":
    hidden()
    generate(*sys.argv[1:])
