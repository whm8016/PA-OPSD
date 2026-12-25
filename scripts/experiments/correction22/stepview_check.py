"""Read-only QA of the generated local HTML using a fresh headless browser, fully offline."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
from . import R,read,dump,sha,hidden
from .stepview import load,LABELS,MARK


def check(view,save):
    assert view.isalnum() and save.isalnum()
    here=R/view
    target=here/"同前文七种接法.html"
    folder=R/save
    folder.mkdir()
    v=read(here/"verified.json")
    samples,files=load()
    assert v["inputs"]==files and v["html"]==sha(target)
    tests=[]
    with sync_playwright() as app:
        browser=app.chromium.launch(headless=True,args=["--disable-background-networking","--disable-sync"])
        for width in [390,1280]:
            ctx=browser.new_context(viewport={"width":width,"height":930},offline=True)
            tab=ctx.new_page()
            tab.set_default_timeout(5000)
            errors=[]
            tab.on("pageerror",lambda exc:errors.append(str(exc)))
            tab.on("request",lambda r:None if r.url.startswith("file:") else errors.append("unexpected request"))
            tab.goto(target.resolve().as_uri())
            def section(n):
                sel=tab.locator("section:visible")
                tab.locator(f"#s{n}:visible").wait_for()
                assert sel.get_attribute("id")==f"s{n}"
                assert tab.locator("#pick").input_value()==str(n)
                assert tab.evaluate("()=>document.documentElement.scrollWidth<=innerWidth+1")
                return sel
            section(27)
            tab.screenshot(path=folder/f"example{width}.png",full_page=True)
            for x in samples:
                tab.select_option("#pick",str(x["n"]))
                page=section(x["n"])
                assert page.locator("blockquote .literal").text_content()==x["text"]
                assert page.locator(".question").text_content()==x["question"]
                data=page.locator(".answer").evaluate_all("""rows=>rows.map(r=>[
                    r.dataset.arm,r.querySelector('.literal').textContent,r.querySelector('.badge').textContent,
                    r.querySelector('.reason').firstChild.nodeValue,!!r.querySelector('small')])""")
                assert data==[[k,x["ans"][k]["text"],MARK[x["ans"][k]["mark"]],
                    x["ans"][k]["why"],x["ans"][k]["match"]]for k in LABELS]
            tab.click("#next");section(samples[0]["n"])
            tab.click("#prev");section(samples[-1]["n"])
            for n in (27,31,57,12,104):
                tab.click(f'a[href="#s{n}"]')
                section(n)
            assert not errors,errors
            tests.append(dict(width=width,clips=154,selected=22,jumps=7,errors=errors,png=sha(folder/f"example{width}.png")))
            ctx.close()
        browser.close()
    dump(folder/"verified.json",dict(test=sha(Path(__file__)),source=view,document=v["html"],
         results=tests,steps=0,forward=0,api=0))
    print(tests)


if __name__=="__main__":
    hidden()
    check(*sys.argv[1:])
