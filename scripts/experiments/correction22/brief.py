"""Render the finalized training comparison and its attribution limits onto one self-contained A4 sheet."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import json,re,sys
from . import R,SRC,read,sha,rows,dump,hidden


def number(x,signed=False):
    z=Decimal(str(x)).quantize(Decimal(".001"),rounding=ROUND_HALF_UP)
    text=f"{z:+.3f}" if signed else f"{z:.3f}"
    return text.replace("-","−")


def interval(x):
    loc=lambda v:100*(v+.25)/.80
    lo,hi=x["ci"]
    assert lo<=x["mean"]<=hi and -.25<=lo<=hi<=.55
    return f'<div class="axis"><b></b><span style="left:{loc(lo):.6f}%;width:{loc(hi)-loc(lo):.6f}%"></span><i style="left:{loc(x["mean"]):.6f}%"></i></div>'


def generate(tag):
    assert re.fullmatch("brief[0-9]+",tag)
    dest=R/tag
    dest.mkdir()
    sources={}
    def meta(name):
        z=R/name/"verified.json"
        sources[name]=sha(z)
        return read(z)
    refs=meta("links01")["inputs"]
    assert all(h==sha(R/d/"verified.json") for d,h in refs.items())
    m=meta("main01")
    g=m["metrics"]["all"]
    start=meta("startscore01")
    base=start["metrics"]["all"]["sft"]
    assert g["n"]==base["valid"]==140 and g["questions"]==92
    assert start["n"]==140 and start["total"]==912
    assert m["protocol"]["model"]=="deepseek-v4-flash"
    assert abs(base["mean"]["mean4"]-2.8589285714285713)<1e-10
    local=meta("localdev01")["counts"]["all"]["arms"]
    response=meta("cuts01")["observations"]
    marks=meta("repeatcheck01")
    onset=meta("sourcecheck01")["behavior"]["direct"]
    assert onset["n"]==89 and onset["arms"]["ce"]["transfer_end"]==17
    assert marks["changes"]["ce"]["pairs"]["2-1"]["old"]==40
    assert marks["changes"]["ce"]["pairs"]["2-1"]["new"]==25
    assert marks["changes"]["ce"]["pairs"]["0-0"]["ci"][1]>0
    fixes=rows(R/"cuts01/cases.jsonl")
    assert meta("cuts01")["cases"]==sha(R/"cuts01/cases.jsonl")
    math=[x for x in fixes if x["kind"]=="数学" and x["kl"]]
    assert [x["new"] for x in math]==["从","你能","注意","另一个","先"]
    assert response["kl"]["selected"]["teacher_new"]==0 and response["kl"]["selected"]["n"]==16
    assert response["ce"]["selected"]["n"]==13
    assert meta("influence01")["exposure"]["ce"]["fallback_ce"]==115
    assert local["ce"]["process"]==75 and local["sft"]["error"]==61
    assert local["sft"]["progress"]==65 and local["ce"]["progress"]==94
    assert meta("pairedold01")["estimates"]["valid"]["demo"]==140
    assert number(g["arms"]["demo"]["mean"]["mean4"])=="3.171"
    assert number(g["arms"]["ce"]["mean"]["mean4"])=="3.136"
    out=[]
    for arm,name in [("ce","纯 CE"),("mix","CE、KL 各半"),("kl","纯 KL")]:
        result=meta(arm+"_fit02")
        s=g["arms"][arm]
        assert s["n"]==s["valid"]==140 and result["fit"]==128 and result["steps"]==32
        assert result["accepted"]==response[arm]["selected"]["n"]
        x=start["metrics"]["all"]["differences"][arm]["mean4"]
        assert x["compared"]==140 and abs(x["mean"]-s["mean"]["mean4"]+base["mean"]["mean4"])<1e-10
        out.append(f'<div class="line {arm}"><strong>{name}</strong><span>{result["accepted"]}/128</span>'
                   f'<b>{number(s["mean"]["mean4"])}</b><b>{number(x["mean"],True)}</b>{interval(x)}'
                   f'<span>{number(x["ci"][0],True)} 至 {number(x["ci"][1],True)}</span></div>')
    replacements={"@@ROWS@@":"".join(out),"@@BASE@@":number(base["mean"]["mean4"])}
    for key,label in [("mix-ce","MAIN"),("ce-demo","DEMO")]:
        d=g["differences"][key]["mean4"]
        assert d["ci"][0]<0<d["ci"][1]
        replacements["@@"+label+"@@"]=number(d["mean"],True)
        replacements["@@"+label+"CI@@"]=" 至 ".join(number(v,True) for v in d["ci"])
    src=SRC/"brief.html"
    page=src.read_text("utf8")
    for k,v in replacements.items():
        assert k in page
        page=page.replace(k,v)
    assert "@@" not in page
    original=dest/"首答一页.html"
    original.write_text(page,encoding="utf8",newline="\n")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        tab=browser.new_page(viewport=dict(width=794,height=1123),offline=True)
        errors=[]
        tab.on("request",lambda r:errors.append(r.url) if not r.url.startswith("file:") else None)
        tab.on("pageerror",lambda e:errors.append(str(e)))
        tab.goto(original.resolve().as_uri())
        tab.emulate_media(media="print")
        bounds=tab.evaluate("""async()=>{
           await document.fonts.ready;
           return [document.body.scrollWidth,document.body.scrollHeight,document.querySelector('footer').getBoundingClientRect().bottom]
        }""")
        assert not errors
        tab.screenshot(path=str(dest/"view.png"),full_page=True)
        pdf=dest/"首答一页.pdf"
        tab.pdf(path=str(pdf),prefer_css_page_size=True,print_background=True,tagged=True)
        browser.close()
    print(bounds,flush=True)
    assert bounds[0]<=795 and bounds[1]<=1123 and bounds[2]<=1110
    dump(dest/"rendered.json",dict(script=sha(Path(__file__)),template=sha(src),sources=sources,
        html=sha(original),pdf=sha(pdf),bounds=bounds,steps=0,api=0,forward=0))


if __name__=="__main__":
    hidden()
    generate(sys.argv[1])
