"""Headless local rendering and full-text checks for both screen widths."""
import sys,csv
from pathlib import Path
from playwright.sync_api import sync_playwright
from ..history_retrieval420.live_gpu import dump,read,sha

out=Path(sys.argv[1]); folder=out.parent/sys.argv[2];pagefile=folder/"逐人对照.html"
data=read(folder/"verified.json")
assert data["sha"]==sha(pagefile)
with (out.parent/sys.argv[3]/"paired.csv").open("r",encoding="utf-8-sig",newline="") as f:
    source=list(csv.DictReader(f))
errors=[]
checks={}
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True)
    for width in (390,1280):
        p=browser.new_page(viewport={"width":width,"height":900})
        p.on("pageerror",lambda e:errors.append(str(e)))
        p.goto(pagefile.resolve().as_uri())
        assert p.locator("article").count()==2
        p.locator("summary").click()
        checked=0
        for ep in data["epochs"]:
            p.locator("nav button").nth(int(ep)-1).click()
            pairs=p.evaluate("""()=>Object.keys(data.pairs[epoch]).map(i=>{
                current=Number(i);render();
                if (document.documentElement.scrollWidth>innerWidth) throw new Error("Overflow "+i);
                return [...document.querySelectorAll('article pre')].map(x=>x.textContent)
                })""")
            for j,(raw,clean) in enumerate(pairs):
                for key,t in (("raw",raw),("clean",clean)):
                    expected=next(x for x in source if x["轮次"]==ep and x["示范"]==key and int(x["开发行"])==j+1)
                    assert t==expected["首答"]
                    checked+=1
        p.locator("nav button").first.click()
        p.select_option("#filter","day")
        assert p.evaluate("filtered.map(x=>x.i)")==[87,111]
        p.click("#next")
        assert p.locator("#pos").input_value()=="111"
        p.fill("#pos","1")
        p.press("#pos","Tab")
        assert p.locator("#prompt").text_content().startswith("当前题")
        assert checked==len(source) and not errors
        checks[width]=checked
        p.close()
    browser.close()
dump(out/"verified.json",dict(checked=checks,errors=errors,sha=sha(pagefile)))
print(checks)
