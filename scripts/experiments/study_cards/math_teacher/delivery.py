"""Cross-check the published Markdown cells and local source files against archived artefacts."""
from pathlib import Path
import re
from statistics import mean
import pymupdf as pdf
from . import ROOT
from .ship import pin
from ...tutor_repair.task import add,digest,read,write,rows

def check_tables(out):
    data=(ROOT/"结果.md").read_text("utf8")
    tables=[[ [c.strip().replace("−","-") for c in line.strip("|").split("|")][1:] for line in block.splitlines()[2:] ]
            for block in re.findall(r"(?:^\|.*\n)+",data,re.M)]
    assert len(tables)==13
    done=[]
    def check(number,expected):
        found=tables[number]
        assert len(found)==len(expected),(number,len(found),len(expected))
        for i,(a,b) in enumerate(zip(found,expected,strict=True)):
            vals=[str(x) for x in b]
            assert a==vals,(number,i,a,vals)
        done.append(dict(number=number+1,rows=len(found),cells=sum(map(len,found))))
    take=lambda s,f:read(pin(s,f+".json"))
    arms=["raw","focus","quote","guided","donor"]
    old=take("score01","summary")
    new=take("quote_score01","summary")["all"]
    both=take("quote_score01","orders")["all"]
    check(0,[[old["all"][ord_][k]["pass_all"] for ord_ in ("forward","reverse")]+
             [old["all"]["both"][k][m] for m in ("math_ok","fact_ok")]+[old["fresh19"]["both"][k]["pass_all"]]
             for k in ("raw","guard","role","own","swap","repeat","unrelated","checked","personal","switched")])
    feat=take("feature_score01","results")
    check(1,[[f'{feat[f]["auc"][k]:.4f}' for f in ("student_all","student_matched","q_all")]+[f'{feat["full"]["logloss"][k]:.5f}']
             for k in ("window","control","own","swap")])
    check(2,[[new[ord_][k]["pass_all"] for ord_ in ("forward","reverse")]+[both[k]["stable"]]+
             [new["both"][k][m] for m in ("math_ok","fact_ok","matched")] for k in arms])
    trace=take("sensitivity01","trace")["all"]["quote"]
    check(3,[[f'{trace[k+"_kl"]["mean"]:.5f}']+[f'{trace[k+"_"+m]["mean"]:.2%}' for m in ("kl8","grad8","grad1st")]
             for k in ("current","equal")])
    probe=rows(pin("probe_score01","samples.jsonl"))
    check(4,[[f'{mean(r["check"][m][k] for r in probe if not h or r["anchor"]==h):.3f}' for k in arms]
             for h in ("","3816") for m in ("history","current")])
    trained=take("step_audit01","audit")["groups"]
    stages=["base","g1_ce","g1_fixed","g1_live","g2_ce","g2_fixed","g2_live","g2_sham","g2_updated"]
    seeds=("42","314")
    def join(rows0):
        return [" / ".join(map(str,z)) for z in zip(*rows0,strict=True)]
    def pair(k,get):
        return join([get(k+"_"+s) for s in seeds]) if k!="base" else get(k)
    delta=[]
    for k in stages[1:]:
        a=pair(k,lambda x:[f'{trained[x]["kl"]["n"]:,}' if "kl" in trained[x] else "无",
                         f'{trained[x]["l2"]:.4f}',f'{trained[x]["effective"]:.4f}'])
        if k.endswith("_ce"):a[0]="无"
        delta.append(a)
    check(5,delta)
    detail=take("conservation01","results")
    counts=take("deployment_score01","summary")
    each=counts["other"]
    audit=take("readout_audit02","checks")["counts"]
    def n(x,g):return counts[g][x]["pass_all"]
    check(6,[pair(k,lambda x:[n(x,"other"),f'{each[x]["balanced"]:.1%}',detail[x]["no_first"]]+
             [n(x,g) for g in ("other_unadapted","other_adapted","other_nonparallel","same")]) for k in stages])
    ab={(r["arm"],r["reference"],r["seed"]):r for r in rows(pin("deployment_score01","contrasts.jsonl"))
           if (r["group"],r["metric"])==("other","pass_all")}
    plan=[(1,0),(2,1),(3,2),(4,1),(5,2),(6,3),(6,5),(8,7),(8,6)]
    check(7,[join([[ab[stages[i],stages[j],s][m] for m in ("gain","loss","both","neither","same_text")]
                   for s in seeds]) for i,j in plan])
    check(8,[pair(k,lambda x:[n(x,g) for g in ("1102","1120","1125","2288","3261","3817")]+
                            [detail[x]["report"],detail[x]["repeat"]["same_words"]]) for k in stages])
    check(9,[pair(k,lambda x:[each[x][m] for m in ("first","math_ok","fact_ok","grounded","action_ok","complete")]) for k in stages])
    check(10,[pair(k,lambda x:[each[x]["strict"],detail[x]["partial"],detail[x]["without_1125"]]+
                   [audit[x][m] for m in ("direct","no_prior","independent_old")]) for k in stages])
    check(11,[pair(k,lambda x:[detail[x]["handling"][m] for m in ("ask","state","apply","subtract","conflict","none")]+
                         [n(x,"same")]) for k in (stages[0],*stages[-3:])])
    dx=take("verify_deploy_first01","diagnosis")
    check(12,[[sum(r),*r,f'{r[i]/sum(r):.1%}' if sum(r) else "无定义"] for i,r in enumerate(dx["confusion"])])
    write(out/"tables.json",done)
    return sum(r["cells"] for r in done)

def run(out):
    s=Path("papers/LongTutor_复测补读_20261218")
    src=read(s/"来源与校验.json")
    assert len(src)==len({e["sha256"] for e in src})==80
    bib=(s/"LongTutor80.bib").read_text("utf8")
    assert len(set(re.findall(r"^@\w+\{([^,]+),",bib,re.M)))==80
    for rec in src:
        path=Path(rec["path"])
        with path.open("rb") as f:assert f.read(5)==b"%PDF-"
        assert digest(path)==rec["sha256"]
        with pdf.open(path) as p:assert p.page_count==rec["pages"]
        add(out/"samples.jsonl",rec)
    path=Path("docs/LongTutor_研究设计_20261218")
    base=path/"LongTutor_学生建模与在策略自蒸馏_研究方案.pdf"
    assert digest(base)=="061416c5e2196f9c8670dd8f0d41edca258c5057f72311bb13c83af1aeb214ca"
    rep=read(ROOT/"report_update.json")
    assert digest(rep["destination"])==rep["after"] and digest(ROOT/"研究路线增页.pdf")==rep["excerpt"]
    assert rep["unchanged_nonfooter_pages"]==251 and rep["pages"]==256
    for file,n in [(base,8),(path/"LongTutor_学生建模_OPSD与自进化_70篇文献版.pdf",19),(ROOT/"研究路线增页.pdf",5)]:
        with pdf.open(file) as f:assert f.page_count==n
    cells=check_tables(out)
    verify=dict(items=len(src),recent=sum(bool(re.search(r"202[56]",e["venue"])) for e in src),
                pages=sum(e["pages"] for e in src),cells=cells,tables=13,api=0,steps=0,
                hashes={f.name:digest(f) for f in [*path.glob("*.pdf"),*path.glob("*.docx"),path/"复盘与后续验证.md",
                 s/"论文方法与实验对照.html",s/"LongTutor80.bib",ROOT/"结果.md",ROOT/"可比样本.md",ROOT/"审阅.md",
                 pin("view02","逐人复测.html"),ROOT/"研究路线增页.pdf",Path(rep["destination"])]})
    write(out/"checks.json",verify)
    print({k:v for k,v in verify.items() if k!="hashes"})
