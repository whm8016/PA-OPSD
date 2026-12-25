"""Offline inspection of original transcripts. No web requests, third-party scripts or credentials in the page."""
import json,sys,html,re
from . import R,P,read,rows,lines,dump,sha,qid,header,card,hidden
from .approval import REJECT
from ..expert21 import engine

def display_note(i,question,why):
    if i==41 and str(question)=="5052" and why.startswith("30 应整除人数"):
        return "复核勘误。30 要能被人数整除。用 35 除以人数才余 5。一次答对也无法证明已掌握规则。"
    return why

def materialize(labels):
    learners=rows(P/"fit.jsonl")
    demo=R/"demoaudit01"
    validation=read(demo/"verified.json")
    assert validation["raw"]==sha(demo/"targets.jsonl") and validation["audit"]==sha(R/validation["source"]/"lock.json")
    audit=rows(demo/"targets.jsonl")
    suggestion=R/"alternatives02"
    alternative=read(suggestion/"verified.json")
    assert alternative["train"]==0 and alternative["versions"]["verified"]==sha(demo/"verified.json")
    assert alternative["hash"]==sha(suggestion/"candidates.jsonl")
    proposed=rows(suggestion/"candidates.jsonl")
    assert len(audit)==len(learners)==128
    data={}
    signals={}
    # Every stored point refers to the logits measured in that branch's actual training step.
    # Only the first batch has identical prefixes across all three training jobs.
    force=R/("influencetech01" if "_smoke" in labels[0] else "influence01")
    fc=read(force/"verified.json")
    assert sha(force/"edits.jsonl")==fc["events"]
    assert sha(R/fc["paired"]/"verified.json")==fc["bindings"][fc["paired"]]
    pair=read(R/fc["paired"]/"verified.json")
    assert sorted(labels)==sorted(pair["labels"])
    forces={(x["branch"],x["i"]):x for x in rows(force/"edits.jsonl")}
    for label in labels:
        assert re.fullmatch(r"(ce|kl|mix)_(fit|smoke)\d+",label)
        job=R/label
        v=read(job/"verified.json")
        a=v["key"]
        assert pair["input"][a]==sha(job/"verified.json")
        assert a not in data and sha(job/"detail.jsonl")==v["detail"]
        signals[a]=dict(label=label,accepted=v["accepted"],n=v["fit"],technical=v["smoke"],sha=sha(job/"verified.json"),
                        audit=sha(demo/"verified.json"),possible=sha(suggestion/"verified.json"),forces=sha(force/"verified.json"))
        people=[]
        for z,u in zip(rows(job/"detail.jsonl"),rows(job/"result/rollouts.jsonl"),strict=True):
            i=z["i"];sub=job/"live"/f'{z["step"]:02d}'
            x=learners[i]
            j=i%4
            t=read(sub/"tasks.json")[j]
            r=read(sub/"reviews.json")[j]
            y=read(sub/"reply.json")["answers"][j]
            assert z["id"]==u["id"]==x["id"]==t["id"] and y["review"]==r["key"]==u["review"]
            o=r["outcome"]
            draft=t["draft"]["content"]
            if "edit" in o:
                e=o["edit"];qt=e["quote"]
                left,right=qt["chars"]
                assert draft[left:right]==qt["quote"]
                view=dict(claim=[draft[:left],draft[left:right],draft[right:]],why=e["why"],proposal=e["text"],
                        kind=e["type"],qs=qt["tokens"],chars=qt["chars"],raw=e["span"]["quote"],k=e["k"],
                        old=engine().decode([e["b"]],skip_special_tokens=False),new=engine().decode([e["a"]],skip_special_tokens=False),
                        oldID=e["b"],newID=e["a"],exact=qt["exact_edges"])
                if o["decision"]=="candidate":
                    from .approval import judgment
                    jn=read(R/"rationales"/(r["key"]+".json"))
                    signed=judgment(t,r)
                    assert jn["category"]==signed["category"]==y["category"] and jn["i"]==i
                    assert jn["key"]==r["key"] and jn["binding"]==t["binding"]
                    view.update(rationale=jn["rationale"])
            else:
                view=dict(claim=[draft,"",""],why=o.get("reason",""),proposal="",kind=o["decision"])
            view.update(i=i,q=qid(x),step=z["step"],ce=z["ce"],kl=z["kl"],student=z.get("student"),
                teacher=z.get("contrast"),shift=z.get("teacher_gain"),accepted=y["accepted"],category=y["category"],
                reason=REJECT.get(y["category"],""),first=u["student_index"],teacher_first=u["teacher_index"],
                fallback=engine().decode(u["gold"],skip_special_tokens=True) if not y["accepted"] and z["ce"] else "",
                question=header(x).split("知识点:")[0].strip(),history=card(x)["可引用历史"])
            if view["fallback"]:
                evidence=audit[i]
                assert evidence["id"]==x["id"] and evidence["reply"]==view["fallback"]
                assert proposed[i]["id"]==evidence["id"] and proposed[i]["original"]==view["fallback"]
                view["check"]=dict(source="旧版原稿" if evidence["prior"] else "DeepSeek 示范",
                    suggested=proposed[i]["alternative"] if proposed[i]["changed"] else "",
                    comments=display_note(i,view["q"],evidence["why"]),flags=[label for flag,label in (
                        ("error","数学或条件错误"),("direct","代答"),("unsupported","历史断言缺证"),
                        ("uncertain","未决或缺图"),("transfer","有据迁移")) if evidence[flag]])
            if y["accepted"]:
                datum=forces.pop((a,i))
                assert (datum["k"],datum["a"],datum["b"],datum["q"])==(view["k"],view["newID"],view["oldID"],view["q"])
                assert datum["ce_length"]==len(u["gold"])-view["k"]
                view["forces"]=datum
                prefix=engine().decode(u["tokens"][:view["k"]],skip_special_tokens=False)
                if draft.startswith(prefix) and view["proposal"].startswith(prefix):
                    view["common"]=prefix
                view["inside"]=view["qs"][0]<=view["k"]<view["qs"][1]
            people.append(view)
        assert len(people)==v["fit"]
        data[a]=people
    assert not forces and len({len(x) for x in data.values()})==1
    return data,signals

def make(tag,labels):
    assert tag.isalnum()
    d=R/tag;d.mkdir()
    data,meta=materialize(labels)
    raw=json.dumps(dict(groups=data,meta=meta),ensure_ascii=False,separators=(",",":"))
    raw=raw.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    src=Path(__file__).with_name("reader.html")
    tpl=src.read_text("utf8")
    assert tpl.count("**PAYLOAD**")==1
    output=d/"逐题纠错.html"
    output.write_text(tpl.replace("**PAYLOAD**",raw),encoding="utf8")
    dump(d/"verified.json",dict(sha=sha(output),source=sha(src),meta=meta))
    print(output,meta)

from pathlib import Path
if __name__=="__main__":
    hidden()
    make(sys.argv[1],sys.argv[2:])
