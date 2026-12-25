"""Offline smoke test for all the paired views and the narrow layout."""
from .common import *
from playwright.sync_api import sync_playwright
import sys
def main(out,p):
    src=p/"index.html"
    signature=read(p/"verified.json")
    assert sha(src)==signature["output"]
    with sync_playwright() as pw:
        chrome=pw.chromium.launch(headless=True)
        ctx=chrome.new_context(viewport={'width':1300,'height':960},device_scale_factor=1)
        ctx.set_offline(True)
        tab=ctx.new_page()
        errors=[];external=[]
        tab.on('pageerror',lambda e:errors.append(str(e)))
        tab.on('request',lambda r:external.append(r.url[:20]) if not r.url.startswith(("file:","data:")) else None)
        tab.goto(src.resolve().as_uri(),wait_until="load")
        assert tab.locator('#count').inner_text()=='140 / 140'
        assert tab.locator('#loss img').evaluate("e=>e.complete && e.naturalWidth>1000")
        def width():
            assert tab.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        width()
        tab.locator("#number").fill("12")
        assert tab.locator("#count").inner_text()=="1 / 140"
        tab.screenshot(path=str(out/"desktop.png"))
        tab.locator("#clear").click()
        tab.locator("#all summary").click()
        assert tab.locator("tbody tr").count()==len(signature["keys"])
        tab.locator("#all summary").click()
        tested=tab.evaluate("""() => {
        let n=0
        for(const a of tags)for(const b of tags){
          $('left').value=a; $('right').value=b;overview();
          if(list.length!==140)throw new Error("population");
          if($('a').querySelector('h3').innerText!=M[a].title || $('b').querySelector('h3').innerText!=M[b].title)throw new Error("labels")
          for(const r of [1,12,21,92,140]) {
            curr=r; render();
            if($('a').querySelector('pre').textContent!==C[r-1].items[a].text || $('b').querySelector('pre').textContent!==C[r-1].items[b].text) throw new Error('content')
          }
          n++;
        }
        return n;
        }""")
        assert tested==len(signature["keys"])**2
        if signature.get("math_review"):
            tab.locator("#left").select_option("v4_public")
            for tag,totals in [("v4_public",[55,18,7,65,6]),("v4cycle02e4",[48,37,6,73,7])]:
                tab.locator("#right").select_option(tag)
                for flag,n in zip(["mathE","mathU","direct","either","high"],totals,strict=True):
                    tab.locator("#risk").select_option(flag)
                    assert tab.locator("#count").inner_text()==f"{n} / 140"
            tab.locator("#number").fill("140")
            assert tab.locator("#count").inner_text()=="1 / 140"
            assert "右边" in tab.locator("#b .mathreview").inner_text()
            tab.locator("#b").evaluate("e=>e.scrollIntoView()")
            tab.screenshot(path=str(out/"math.png"))
            tab.locator("#right").select_option("mix01")
            assert tab.locator("#risk").input_value()==""
            assert tab.locator('#risk option[value="mathE"]').is_disabled()
            tab.locator("#clear").click()
            tab.evaluate("window.scrollTo(0,0)")
        if "mix01" in signature["keys"]:
            tab.locator("#left").select_option("v4_public")
            tab.locator("#right").select_option("mix01")
            assert "12/140" in tab.locator("#overview").inner_text()
            assert tab.locator('#change option[value="win"]').is_disabled()
            assert tab.locator("#attribution").is_hidden()
            tab.locator("#number").fill("21")
            assert tab.locator("#count").inner_text()=="1 / 140"
            assert "未取得有效评分" in tab.locator("#b .scorebar").inner_text()
            assert "分差" not in tab.locator("#qtitle").inner_text()
            assert "7a" in tab.locator("#b .resp").inner_text().replace(" ","")
            tab.screenshot(path=str(out/"missing.png"))
            tab.locator("#clear").click()
        tab.locator("#left").select_option("v4_public")
        tab.locator("#right").select_option("acycle01e2")
        assert tab.locator('#change option[value="win"]').is_enabled()
        tab.locator("#risk").select_option("none")
        assert tab.locator("#count").inner_text()=="4 / 140"
        tab.locator("#number").fill("21")
        assert "苹果" in tab.locator("#b .resp").inner_text()
        tab.locator("#clear").click()
        tab.locator("#find").fill("NOTPRESENT23986")
        assert tab.locator("#count").inner_text()=="0 / 140"
        tab.locator("#clear").click()
        tab.locator("#right").select_option("v4cycle02e2")
        tab.locator("#attribution").click()
        assert tab.locator("#count").inner_text()=="8 / 140"
        assert "[3816]" in tab.locator("#qtitle").inner_text()
        tab.locator("#clear").click()
        tab.locator("#risk").select_option("E")
        assert tab.locator("#count").inner_text()=="34 / 140"
        for scope,n in [("seen",27),("absent",14),("unknown",28)]:
            tab.locator("#risk").select_option(scope)
            assert tab.locator("#count").inner_text()==f"{n} / 140"
            if scope=="absent":
                tab.locator("#b .long").first.locator("summary").click()
                assert "仅供核查" in tab.locator("#b .long").first.inner_text()
                assert tab.evaluate('list.every(x=>x.inputs.V4.omitted.length>0)')
        tab.locator("#clear").click()
        tab.locator("#jump").select_option("12")
        tab.locator("#next").click()
        assert tab.locator("#jump").input_value()=="13"
        tab.locator("#prev").click()
        assert tab.locator("#jump").input_value()=="12"
        tab.set_viewport_size({"width":390,"height":844})
        tab.locator("#a .long").last.locator("summary").click()
        tab.locator("#a").evaluate("e=>e.scrollIntoView()")
        width()
        tab.screenshot(path=str(out/"mobile.png"))
        tab.locator("#all summary").click();width()
        assert not errors and not external,(errors,external)
        dump(out/"verified.json",dict(test=sha(Path(__file__)),reader=sha(src),pairs=tested,external=external,
                        errors=errors,offline=True,browser=chrome.version,narrow=390,wide=1300))
        chrome.close()
if __name__=="__main__":
    main(Path(sys.argv[1]),R/sys.argv[2])
