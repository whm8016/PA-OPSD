"""Public messages only at the feature boundary. No outcome in item selection."""
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from ...diagnoser_evidence.evidence import fields
from ..harness.experiment import data, src, root, packet, lines, dump
from ..harness.harness import classifier
from . import BASE

KNOWN = set("768 2189 770 771 3261 1101 1104 2276 2277 3812 3813 3814 3815 3816 3817".split())
TRAIN = src / "sft_memory_first.jsonl"
FOLDS = classifier / "selection420.json"
TRAIN_HASH = "dd01134a0c0b3065e37dec64027de975c0e77e71c63e5721ac70004fff346fbf"
ARMS = ["A","B","C","D","E","recent","recent_D"]
MONTHS = [f"2021-0{i}" for i in range(1,6)]
def checked(run, name):
    folder=BASE/run
    status=data.read_json(folder/"status.json")
    assert status["status"]=="done" and data.digest(folder/name)==status["files"][name]
    assert data.read_json(folder/"config.json")["plan"]==data.digest(BASE/"预案.md")
    return folder/name

def public(all_splits=False):
    data.verify(src)
    assert data.digest(TRAIN)==TRAIN_HASH
    parts=[TRAIN]+([src/"stage2.jsonl",src/data.DEV_PROMPTS] if all_splits else [])
    out=[]
    for f,m in zip(parts,[420,140,140]):
        rows=data.read_jsonl(f)
        assert len(rows)==m
        for r in rows:
            p=dict(sample_id=r["sample_id"],messages=r["messages"][:2])
            assert [x["role"] for x in p["messages"]]==["system","user"]
            cur,h=packet.tb.cc.unpack(p)
            assert len(h)==199
            out.append((p,cur,h))
    assert len({x["sample_id"].split("||")[0] for x,c,h in out})==len(out)
    return out

def sha(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()

def stem(raw):
    s=raw.split("\n知识点:")[0]
    s=re.sub(r"^\[\d+\]\n","",s)
    s=re.split(r"\n[AＡ][:：]",s)[0]
    s=re.sub(r"^(?:填空|单选|多选|判断|解答)[:：]","",s)
    s=re.sub(r"question_\d+-image_\d+","[图]",s)
    s=unicodedata.normalize("NFKC",s).replace("$","")
    return re.sub(r"\s+","",s).replace("。",".").replace("，",",")

def template(body):
    s=re.sub(r"[\d]+(?:\.\d+)?","#",body)
    s=re.sub(r"小[红明兰丽刚华军光芳强青英亮鹏刚玉]","小某",s)
    return sha(s)[:20]

def stratum(s):
    if re.search(r"给了?|转交|送出|拿[走出]|放[进入]|取[出走]|调[入出]|卖[掉出]|借[出给走]|分走|增加|减少|用去|吃[了掉]|运[走进出]|添[上加]|倒入|转移",s):
        return "flow"
    if "倍" in s:
        return "ratio"
    return "other"

def fold(t):
    return int(sha("cross1218-"+t),16)%5

def catalog(items):
    by=defaultdict(list)
    for q,s in items.items(): by[template(s)].append(q)
    used={template(items[q]) for q in KNOWN}
    result={}
    for t,qs in by.items():
        split="anchor" if t in used else ("audit" if int(sha("audit1218-"+t),16)%3==0 else "design")
        for q in qs:
            result[q]=dict(q=q,body=items[q],template=t,group=stratum(items[q]),split=split,fold=fold(t))
    return result

def run(out):
    rows=public()
    items={}
    n=Counter()
    samples=[]
    for i,(p,cur,h) in enumerate(rows,1):
        dates=[]
        for v in h+[cur]:
            a=fields(v)
            q=a["qid"]
            s=stem(v)
            assert q and a["date"] and a["result"] in ("正确","错误")
            assert items.setdefault(q,s)==s
            dates.append(a["date"])
            n[q]+=1
        assert dates==sorted(dates)
        samples.append(dict(row=i,id=p["sample_id"],q=q,events=len(h),ties=dates[:-1].count(dates[-1])))
    lines(out/"samples.jsonl",samples)
    C=catalog(items)
    lines(out/"items.jsonl",C.values())
    blind=[]
    for key,limit in (("ratio",24),("flow",24),("other",12)):
        chosen={}
        for r in sorted(C.values(),key=lambda r:sha("sample1218-"+r["q"])):
            if r["split"]=="audit" and r["group"]==key:
                chosen.setdefault(r["template"],r)
        blind.extend(sorted(chosen.values(),key=lambda r:sha("view1218-"+r["template"]))[:limit])
    assert len({r["template"] for r in blind})==len(blind)
    lines(out/"review.jsonl",[dict(q=r["q"],body=r["body"]) for r in sorted(blind,key=lambda r:sha("order1218-"+r["q"]))])
    stats=dict(source=TRAIN_HASH,folds=data.digest(FOLDS),events=sum(n.values()),items=len(items),
        templates=len({r["template"] for r in C.values()}),audit_n=len(blind),ties=sum(z["ties"] for z in samples),
        counts=Counter(r["group"]+"_"+r["split"] for r in C.values()),
        occurrences=Counter(k for q,x in n.items() for k in [C[q]["group"]]*x))
    dump(out/"counts.json",stats)
    print(stats)
