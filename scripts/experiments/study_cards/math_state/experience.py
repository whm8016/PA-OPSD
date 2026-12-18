"""Retrospective error recurrence on previously archived, independent training-pool items."""
import re
from collections import Counter
from tokenizers import Tokenizer
from . import BASE
from .common import data,checked,lines,dump,sha
from .panel import LINEAGE,TOKENIZER,encode
from ...tutor_repair.task import facts,split,H,q

CLAIM=re.compile(r"(?:当时你|那时你|你当时)(?:先|把|设|用|写|列|将|算|是用|通过|画|选|找到|想|求|取|假设|得出|看|利用|根据)[^。？！!?\n]*[。！!\n]")
SOFT=re.compile(r"能不能|有没有|可以|也许|可能|是不是|怎样|怎么|试试|是否|如果|建议|应该|吗|呢|不妨")
REPORTED=re.compile(r"\[(\d+)\]你做([对错])了")

def signal(body,visible):
    asserted=[m[0].strip() for m in CLAIM.finditer(body) if not SOFT.search(m[0])]
    wrong=[m[0] for m in REPORTED.finditer(body) if m[1] in visible and visible[m[1]]!=int(m[2]=="对")]
    return dict(claim=bool(asserted),quotes=asserted,reversed=bool(wrong),conflicts=wrong)

def evaluate(z,path):
    labels=["parent",path+"1",path+"2"]
    selected=[{x["i"] for x in z if x["signals"][k]["claim"]} for k in labels]
    a,b,c=selected
    length=min(len(a),len(b))
    ids={r["i"]:r["id"] for r in z}
    ordered=sorted(ids,key=lambda i:sha("1218-experience-"+ids[i]))
    trials=[]
    for name,pool in (("initial",a),("latest",b),("fixed_hash",set(ids))):
        taken=[x for x in ordered if x in pool][:length]
        trials.append(dict(method=name,budget=length,selected=taken,hits=sorted(c&set(taken)),n_hit=len(c&set(taken)),available=len(pool)))
    def transition(old,new):
        return dict(stay=sorted(old&new),appear=sorted(new-old),disappear=sorted(old-new),neither=len(z)-len(old|new))
    return dict(labels=labels,n=[len(s) for s in selected],subjects=[sorted(s) for s in selected],
        transitions=[transition(a,b),transition(b,c)],screen=trials,any=len(a|b|c),all_three=len(a&b&c))

def run(out,panel):
    restricted=data.read_jsonl(checked(panel,"samples.jsonl"))
    main={x["id"] for x in restricted}
    blocked={x["q"] for x in restricted}
    traits={v["id"]:v for v in data.read_jsonl(LINEAGE/"panel01/train.jsonl")}
    assert data.digest(LINEAGE/"panel01/train.jsonl")==data.read_json(LINEAGE/"panel01/manifest.json")["files"]["train.jsonl"]
    run={}
    log={}
    tok=Tokenizer.from_file(str(TOKENIZER))
    for name in ("parent","live1","live2","plain1","plain2"):
        d=LINEAGE/("capture01" if name=="parent" else "fit01")/"result"
        p=d/(name+"_train.jsonl")
        assert data.digest(p)==data.read_json(d/"done.json")["hashes"][p.name]
        log[name]=data.digest(p)
        raw=data.read_jsonl(p)
        assert len(raw)==178 and len({r["id"] for r in raw})==178
        run[name]={x["id"]:x for x in raw if x["id"] not in main}
        assert set(run[name])==set(run["parent"]) and len(run[name])==155
    ids=sorted(run["parent"],key=lambda k:traits[k]["i"])
    z=[]
    for sid in ids:
        t=traits[sid]
        current,yes,no=facts(t)
        assert current not in blocked and sid.split("||")[0] not in {x.split("||")[0] for x in main}
        assert t["prompt"]==encode(tok,t["public"])
        card=split(t)[1]
        vis={q(s):int(s.endswith("结果: 正确")) for s in card[H] if q(s) in yes|no}
        s={}
        for name,items in run.items():
            x=items[sid]
            assert x["prompt"]==t["prompt"] and x["prediction"]==t["prediction"] and tok.decode(x["tokens"])==x["content"]
            s[name]=dict(**signal(x["content"],vis),body_sha=sha(x["content"]),ended=x["tokens"][-1] in (151643,151645))
        z.append(dict(i=t["i"],id=sid,q=current,visible=vis,signals=s))
    lines(out/"paired.jsonl",z)
    stats={name:dict(claim=sum(r["signals"][name]["claim"] for r in z),reversed=sum(r["signals"][name]["reversed"] for r in z),
        items=len({r["q"] for r in z if r["signals"][name]["claim"]}))for name in run}
    summary=dict(n=len(z),q=len({r["q"] for r in z}),disjoint=True,stats=stats,trajectories={p:evaluate(z,p) for p in ("live","plain")})
    dump(out/"results.json",summary)
    dump(out/"settings.json",dict(inputs=log,public=data.digest(LINEAGE/"panel01/train.jsonl"),rule=data.digest(BASE/"旧稿回放约定.md"),
              api=0,panel=panel,claim=CLAIM.pattern,soft=SOFT.pattern))
    print(len(z),summary["q"],stats)
    for name,x in summary["trajectories"].items():
        print(name,x["n"],[[a["budget"],a["n_hit"]] for a in x["screen"]])
