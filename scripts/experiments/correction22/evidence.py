"""Recheck the deposited files, same-input development comparison and local references. No API or GPU."""
import hashlib, re, statistics, sys
from pathlib import Path
from urllib.parse import unquote
from . import R, SRC, read, rows, dump, hidden

FIELDS=("history_score","strategy_score","coherence_score","comprehension_score")
ART={"view01":("逐题纠错.html","sha"),"repeatcheck01":("两轮原答.html","html"),
     "lens01":("一个词的三种方向.html","html"),"devexamples01":("同题三答.html","html"),
     "brief01":("首答一页.pdf","pdf")}

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def scores(records,local,raw,ref,plan,linked,arm):
    assert len(records)==len(local)==len(raw)==len(ref)==len(plan)==len(linked)==140
    values=[]
    for i,(r,z,x,b,u,t) in enumerate(zip(records,local,raw,ref,plan,linked,strict=True)):
        y=t["arms"][arm]
        assert r["index"]==z["i"]==t["i"]==y["i"]==i
        assert r["id"]==z["id"]==x["id"]==b["id"]==u and t["q"]==z["qid"]
        assert x["prediction"]==b["prediction"] and x["prompt"]==b["prompt"]
        assert x["content"]==z["reply"] and y["code"]==z["code"]
        s=r["scores"]
        assert s==y["scores"] and r["reused"]==y["reused"]
        assert set(s)==set(FIELDS)|{"overall_score"} and all(1<=n<=5 for n in s.values())
        val=sum(s[k] for k in FIELDS)/4
        assert val==y["mean"]
        values.append(val)
    return dict(n=len(values),mean=statistics.mean(values),reused=sum(z["reused"] for z in records),
                errors=sum(z["error"] for z in local),progress=sum(z["progress"] for z in local))


def fragment(name,key,lens):
    if not key:return
    group,_,num=key.partition("-")
    assert num.isdecimal() and 0<int(num) and str(int(num))==num
    if name=="一个词的三种方向.html":
        assert group=="fit" and int(num) in lens
    elif name=="逐题纠错.html":
        assert group in ("mix","ce","kl") and int(num)<=128
    elif name in ("同题三答.html","两轮原答.html"):
        assert group=="dev" and int(num)<=140 or name=="同题三答.html" and group=="exp" and int(num)<=128
    else:raise AssertionError((name,key))


class Evidence:
    def __init__(self):
        self.root=Path.cwd().resolve()
        self.files={}
        self.jobs={}

    def check(self,p,want=None):
        p=p.resolve(strict=True)
        name=p.relative_to(self.root).as_posix()
        assert p.is_file()
        if name not in self.files:
            self.files[name]=digest(p)
        if want is not None:
            assert want==self.files[name],name
        return self.files[name]

    def get(self,k):
        p=R/k/"verified.json"
        self.check(p)
        return read(p)

    def job(self,label,technical,arm=None):
        d=R/label
        v=self.get(label)
        self.check(d/"remote.exitcode")
        assert (d/"remote.exitcode").read_text("utf8").strip()=="0"
        self.check(d/"returned.json")
        r=read(d/"returned.json")
        self.check(d/"return.tar",r["archive"])
        for f,h in r["files"].items():
            assert (d/f).resolve().is_relative_to(d.resolve())
            self.check(d/f,h)
        p=d/"payload"
        cfg=read(p/"bind.json")
        self.check(p/"bind.json",v.get("bind"))
        self.check(R/"plan.json",cfg["plan"])
        assert cfg["smoke"]==technical
        for f,h in cfg["sha"].items():
            assert (p/f).resolve().is_relative_to(p.resolve())
            self.check(p/f,h)
        case=dict(technical=technical,steps=v["steps"],archive=r["archive"],returned=len(r["files"]))
        if arm is None:
            assert v["steps"]==v["fit"]==v["dev"]==v["api"]==0
            assert (v["forward"]<128 if technical else v["forward"]==128)
            assert v["forward"]>0
            case["forward"]=v["forward"]
        else:
            assert cfg["weights"]==self.plan["arms"][arm] and v["key"]==arm
            assert cfg["parent"]==v["unmodified_teacher"]==self.plan["parent"]
            assert v["start"]==self.get("pairedfit01")["initial"]
            assert v["min_gradient"]>0 and v["min_change"]>0 and v["teacher_gradients"]==0
            assert (v["fit"],v["steps"],v["n"])==((4,1,4) if technical else (128,32,140))
            self.check(d/"result/responses.jsonl",v["sha"])
            self.check(d/"result/adapter/adapter_model.safetensors",v["student"])
            self.check(d/"detail.jsonl",v["detail"])
            self.check(p/"dev.jsonl",self.plan["source"]["dev.jsonl"])
            self.check(p/"learn.py",self.check(SRC/"learn.py"))
            self.check(p/"loss.py",self.check(SRC/"loss.py"))
            a=rows(d/"detail.jsonl")
            assert [z["id"] for z in a]==self.plan["fit"][:v["fit"]]
            for key in ("ce","kl","accepted"):
                assert sum(z[key] for z in a)==v[key]
            case.update(fit=v["fit"],responses=v["n"],edits=v["accepted"],ce=v["ce"],kl=v["kl"])
        self.jobs[label]=case
        return v

    def main(self):
        self.check(R/"plan.json")
        self.plan=p=read(R/"plan.json")
        assert not p["sealed"] and p["training_pool"]==420
        assert len(set(p["fit"]))==len(p["fit"])==128 and len(set(p["dev"]))==len(p["dev"])==140
        assert not set(p["fit"])&set(p["dev"])
        link=self.get("links01")
        for k,h in link["inputs"].items():
            self.check(R/k/"verified.json",h)
        ll=R/"links01/paired.jsonl"
        self.check(ll,link["data"])
        paired=rows(ll)
        assert len({z["q"] for z in paired})==92
        cuts=self.get("cuts01")
        self.check(R/"cuts01/cases.jsonl",cuts["cases"])
        self.check(R/"movement01/projections.jsonl",self.get("movement01")["rows"])
        self.check(R/"repeatcheck01/people.jsonl",self.get("repeatcheck01")["data"])
        self.check(R/"directions01/cases.jsonl",self.get("lens01")["cases"])
        self.check(R/"brief01/rendered.json",self.get("brief01")["render"])
        for k,h in read(R/"brief01/rendered.json")["sources"].items():
            self.check(R/k/"verified.json",h)
        for k,(f,field) in ART.items():
            self.check(R/k/f,self.get(k)[field])
        ini=self.get("initial01")
        ref=Path(ini["source"])/"result/responses.jsonl"
        self.check(ref,ini["user_file"])
        public=rows(ref)
        start=self.get("startscore01")
        official=self.get("scores01")
        main=self.get("main01")
        assert start["config"]==main["protocol"]==official["config"]
        assert start["total"]==main["calls"]+start["additional"]==912
        assert main["source"]["total"]+official["calls"]==main["calls"]
        loc=self.get("localdev01")
        self.dev={}
        for k in ["sft",*main["arms"]]:
            local=R/"localdev01"/(k+".jsonl")
            self.check(local,loc["records"][k])
            if k=="sft":
                f=R/"startscore01/records.jsonl"
                self.check(f,start["scores"])
                baseline=start["metrics"]["all"]["sft"]
                answers=public
            else:
                for short,pair in [(True,"pairedtech02"),(False,"pairedfit01")]:
                    label=k+("_smoke02" if short else "_fit02")
                    self.check(R/label/"verified.json",self.get(pair)["input"][k])
                    v=self.job(label,short,k)
                assert v["first_exact_replication"] and loc["answers"][k]==v["sha"]
                assert v["diagnosis_fixed_offline"]["matrix"]==ini["diagnosis"]["matrix"]
                answers=rows(R/label/"result/responses.jsonl")
                f=R/"scores01"/(k+".jsonl")
                self.check(f,official["results"][k]["sha"])
                baseline=main["metrics"]["all"]["arms"][k]
            comp=scores(rows(f),rows(local),answers,public,p["dev"],paired,k)
            assert comp["n"]==baseline["valid"] and abs(comp["mean"]-baseline["mean"]["mean4"])<1e-11
            assert comp["reused"]==(start["reused"] if k=="sft" else 0)
            self.dev[k]=comp
        assert sum(q["edits"] for q in self.jobs.values() if not q["technical"])==cuts["actual_training_edits"]
        for short,tag in [(True,"probe_smoke01"),(False,"probe_fit01")]:self.job(tag,short)
        return dict(calls=start["total"],tokens=start["usage"]["total_tokens"],fit=128,dev=140,questions=92,
                    reviewed=main["source"]["total"],scores=official["calls"]+start["additional"],sealed=p["sealed"])

    def extra(self,labels):
        assert len(labels)==5
        for full,name,field in zip(labels,["experience","relation","revisit","fallback","mathcheck"],
                [None,"pairs","rows","pairs","row"],strict=True):
            assert re.fullmatch(name+r"_fit[0-9]+",full)
            for short in (True,False):
                tag=full.replace("_fit","_smoke") if short else full
                v=self.job(tag,short)
                if field:
                    self.check(R/tag/("margins.jsonl" if name=="revisit" else "measured.jsonl"),v[field])
        for k in ("cuts02","directions02","localexp01","examples01","delivery01"):self.get(k)
        d=self.get("delivery01")
        assert not d["prior_text_changes"]
        self.check(R/"delivery01/before.docx",d["earlier"])
        self.check(R/"delivery01/updated.docx",d["updated"])
        self.check(R/"研究路线增页.pdf",d["pdf"])
        self.check(R/"examples01/同题三答.html",self.get("examples01")["html"])
        for k,h in self.get("examples01")["inputs"].items():
            self.check(R/k/"verified.json",h)

    def links(self):
        pages=sorted(R.glob("*.md"))+[SRC/"README.md",R/"cards03/学生状态.md",R/"precision01/复核.md",R/"cross02/旧稿复核.md"]
        lens={r["i"]+1 for r in rows(R/"directions01/cases.jsonl") if r["test"]=="action"}
        assert len(lens)==36
        n=anchors=0
        targets=set()
        for f in pages:
            self.check(f)
            for link in re.findall(r"\]\(([^)]+)\)",f.read_text("utf8")):
                if link.startswith(("http:","https:")):continue
                s,_,a=unquote(link).partition("#")
                if s.startswith("file:"):
                    assert re.match(r"file:///[A-Za-z]:/",s)
                    s=s.removeprefix("file:///")
                assert not s.startswith(("//","\\\\"))
                q=(f.parent/s).resolve(strict=True) if s else f.resolve()
                fragment(q.name,a,lens)
                targets.add(q)
                if q.is_file() and q.is_relative_to(self.root):self.check(q)
                anchors+=bool(a)
                n+=1
        return dict(markdown=len(pages),references=n,unique=len(targets),anchors=anchors)

def run(name,*labels):
    hidden()
    assert __debug__ and re.fullmatch("evidence[0-9]+",name)
    d=R/name
    d.mkdir()
    e=Evidence()
    e.check(Path(__file__))
    summary=e.main()
    if labels:e.extra(labels)
    links=e.links()
    dump(d/"files.json",dict(sorted(e.files.items())))
    receipt=dict(source=digest(d/"files.json"),files=len(e.files),links=links,dev=e.dev,ledger=summary,
                 jobs=e.jobs,api=0,steps=0,forward=0)
    dump(d/"verified.json",receipt)
    print(name,"files",receipt["files"],"jobs",len(e.jobs),links,summary)

if __name__=="__main__":run(*sys.argv[1:])
