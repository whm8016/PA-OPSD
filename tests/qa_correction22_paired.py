"""Test every rendered response and both viewports in an offline Chromium process."""
from pathlib import Path
import json,sys
from playwright.sync_api import sync_playwright

def test_page(page,mode,folder,w,technical):
    if page.locator("#"+mode).is_visible():
        page.click("#"+mode)
    else:
        assert mode=="dev" and page.locator("#dev").get_attribute("aria-pressed")=="true"
    data=json.loads(page.locator("#data").text_content())["deck"][mode]
    n=len(data)
    assert not technical and n==(140 if mode=="dev" else 128) or technical and n>=2
    assert page.locator("#cases option").count()==n
    page.screenshot(path=folder/f"{mode}{w}.png",full_page=True)
    page.click("#next")
    assert page.locator("#cases").input_value()==str(data[1]["i"])
    page.click("#prev")
    page.locator("#histtitle").click()
    assert page.locator("#history").is_visible()
    page.locator("#histtitle").click()
    search=page.locator("#search")
    search.fill("找不到这条记录foobar")
    assert page.locator("#case").is_hidden()
    search.fill(data[0]["q"])
    assert page.locator("#cases option").count()==sum(data[0]["q"] in z["stem"] for z in data)
    search.fill("")
    if mode=="dev":
        opts={"up":sum((z["replies"]["mix"]["mean"] or 0)>(z["replies"]["ce"]["mean"] or 6) for z in data),
              "unrated":sum(any(not a["scores"] and (not a.get("initial") or a.get("assessed")) for a in z["replies"].values()) for z in data)}
        if data[0].get("audit"):
            opts.update(usable=89,wrongonly=22,outsidehelp=10,missed=53)
            for name,old,new in (("cefixed","error","progress"),("cenew","progress","error")):
                opts[name]=sum(old in z["replies"]["sft"]["flags"] and new in z["replies"]["ce"]["flags"] for z in data)
            page.locator("#opportunity").click()
            assert page.locator("#evidence").is_visible() and page.locator("#evidence h3").count()==3
            page.locator("#opportunity").click()
            first=page.locator("article details summary").first
            first.click()
            assert page.locator(".judge").first.is_visible()
            first.click()
        if "sft" in data[0]["replies"]:
            for name,old,new in (("fixed","error","progress"),("newerror","progress","error"),("supported","unsupported","transfer")):
                opts[name]=sum(old in z["replies"]["sft"]["flags"] and new in z["replies"]["mix"]["flags"] for z in data)
    else:
        opts={"gain":sum("target" in z["replies"]["generic"]["flags"] and "target" not in z["replies"]["lesson"]["flags"] for z in data)}
    for k,v in {**opts,"image":sum(x["image"] for x in data),
                "unsupported":sum(any("unsupported" in a["flags"] for a in z["replies"].values()) for z in data),"*":n}.items():
        page.select_option("#filter",k)
        assert page.locator("#cases option").count()==v
    tests=page.evaluate("""() => {
      const errs=[];
      for(const x of deck[mode]){
        $('cases').value=String(x.i);draw();
        const replies=[...$('answers').children];
        if ($('why').textContent!==x.why||$('case').hidden||document.documentElement.scrollWidth>innerWidth||
            $('history').children.length!==x.history.length||replies.length!==Object.keys(x.replies).length||!$('stem').textContent.length)errs.push(x.i);
        for (let j=0;j<replies.length;j++){
          const r=x.replies[modes[mode][j]], a=replies[j];
          if(a.querySelector('.text').textContent!==r.text||
             (mode==='dev'&&(!r.initial||r.assessed)&&a.querySelector('.rating').textContent!==num(r.mean))||
             (r.initial&&(!a.classList.contains("baseline")||(!r.assessed&&a.querySelector(".rating"))))||
             (r.judge&&a.querySelector(".judge")?.textContent!==r.judge)||
             (x.audit&&($("audit").hidden||$("evidence").children.length!==3||
                !$("evidence").textContent.includes(x.audit.math_full.reason)))||
             (r.scores&&a.querySelector(".minor").textContent!=="历史 "+r.scores[0]+"　策略 "+r.scores[1]+"　连贯 "+r.scores[2]+"　易懂 "+r.scores[3])||
             (mode==='exp'&&!$('lesson').textContent.includes(x.rule.lesson)))errs.push([x.i,j]);
        }
      }
      return errs;
    }""")
    assert not tests,(w,mode,tests[:8])
    return dict(width=w,mode=mode,people=n,answers=sum(len(x["replies"]) for x in data))

def run(src,folder,technical):
    folder.mkdir(parents=True,exist_ok=False)
    checks=[];errs=[]
    with sync_playwright() as p:
        b=p.chromium.launch(headless=True)
        for w,h in [(1290,980),(390,854)]:
            page=b.new_page(viewport={"width":w,"height":h},offline=True)
            page.on("pageerror",lambda err:errs.append(str(err)))
            page.on("request",lambda req:errs.append(req.url) if not req.url.startswith("file:") else None)
            page.goto(src.resolve().as_uri())
            modes=page.evaluate("()=>Object.keys(modes)")
            assert modes in (["dev"],["dev","exp"])
            for m in modes:checks.append(test_page(page,m,folder,w,technical))
            for m in modes:
                x=json.loads(page.locator("#data").text_content())["deck"][m][-1]
                page.goto(src.resolve().as_uri()+f"#{m}-{x['i']+1}")
                page.wait_for_function("v=>document.getElementById(v[0]).getAttribute('aria-pressed')==='true'&&document.querySelector('#cases').value===v[1]",arg=[m,str(x["i"])])
                assert page.locator("#why").text_content()==x["why"]
            page.goto(src.resolve().as_uri()+"#exp-999")
            page.wait_for_function("()=>document.querySelector('#dev').getAttribute('aria-pressed')==='true'&&document.querySelector('#cases').selectedIndex===0")
            page.close()
        b.close()
    assert not errs,errs
    with (folder/"verified.json").open("x") as f:json.dump(dict(results=checks,technical=technical,errors=errs),f)
    print(checks)
if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),"--fixture" in sys.argv[3:])
