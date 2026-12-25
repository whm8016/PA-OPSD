"""End-to-end checks of the local reading copy across all conditions and screen widths."""
from pathlib import Path
import hashlib
import json
import sys

from playwright.sync_api import sync_playwright


def run(page, src, dest, w, dark):
    page.set_viewport_size({"width":w, "height":1160})
    page.emulate_media(color_scheme="dark" if dark else "light")
    page.goto(src.as_uri())
    page.wait_for_selector("#duo .answerText")
    assert page.locator("#selectCase").input_value()=="115"
    assert page.locator("#summary tr").count()==5
    assert page.locator("#summary tr").nth(2).locator("td").all_text_contents()[1:]==["11","11","10","9"]
    assert page.locator("#summary tr").nth(3).locator("td").all_text_contents()[1:]==["12","10","10","7"]
    assert page.locator("#progress").text_content().endswith("/ 37")
    def fit():
        sizes=page.evaluate("()=>[document.documentElement.scrollWidth,innerWidth]")
        assert sizes[0]<=sizes[1]+1,sizes
    fit()
    page.screenshot(path=str(dest/("w"+str(w)+".png")),full_page=True)
    page.locator("#swap").click()
    assert page.locator("#left").input_value()=="dk"
    page.locator("#right").select_option("dk")
    assert page.locator("#left").input_value()=="own"
    page.locator("#next").click()
    assert page.locator("#selectCase").input_value()!="115"
    page.locator("#prev").click()
    page.locator("#previous summary").click()
    assert page.locator("#prefix").is_visible()
    assert "说明被除数比除数多出7" in page.locator("#tail mark").text_content()
    page.locator("#search").fill("NOnexistent_topic_203")
    assert page.locator("#none").is_visible() and not page.locator("#body").is_visible()
    page.locator("#clear").click()
    for g,n in (("clean",18),("narrow",16),("both",28),("main",37)):
        page.locator("#cohort").select_option(g)
        assert page.locator("#selectCase option").count()==n
        for a in ("both","end","first","second"):
            page.locator("#rule").select_option(a)
            assert sum(int(page.locator("#"+k).text_content()) for k in ("win","equal","loss"))==n
            fit()
    page.locator("#mode").select_option("fallback")
    assert page.locator("#selectCase option").count()==9
    page.locator("#mode").select_option("all")
    page.locator("#search").fill("2425")
    assert "2425" in page.locator("#question").inner_text() or "2425" in page.locator("#meta").inner_text()
    page.locator("#search").fill("")
    return page.evaluate("""()=>{
        const all=JSON.parse(document.getElementById('records').textContent);
        const select=(id,value)=>{let x=document.getElementById(id);x.value=value;x.dispatchEvent(new Event('change'))};
        let seen=0,miss=0;
        for(let k of Object.keys(all[0].arms)){
            select('left',k);
            for(const row of all){
                select('selectCase',String(row.index));
                const root=document.querySelector('.l.answer .answerText');
                const o=row.arms[k];
                if(root.textContent!==(o.answer||'（没有新增正文）'))throw Error('text');
                const reasons=[...document.querySelectorAll('.l .reason')].map(t=>t.textContent);
                if(reasons[0]!==o.first.why||reasons[1]!==o.second.why)throw Error('review');
                if(document.getElementById('prefix').textContent+document.getElementById('tail').textContent!==row.old.join(''))throw Error('old');
                if(document.documentElement.scrollWidth>window.innerWidth+1)throw Error('width '+row.index+' '+k);
                if(o.fallback)miss++;
                seen++;
            }
        }
        return {seen,miss}
    }""")


def main(src, dest):
    file=Path(src).resolve(strict=True)
    assert file.name=="错稿怎么改.html" and file.is_relative_to(Path("outputs/pa_opsd").resolve())
    dest=Path(dest)
    dest.mkdir(parents=True)
    checksum=hashlib.sha256(file.read_bytes()).hexdigest()
    assert checksum==json.loads((file.parent/"verified.json").read_text("utf8"))["files"][file.name]
    result={"source":checksum,"sizes":{}}
    errors=[]
    online=[]
    with sync_playwright() as p:
        exe=next(x for x in (Path(p.chromium.executable_path),Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")) if x.is_file())
        browser=p.chromium.launch(executable_path=str(exe),headless=True,args=["--disable-background-networking"])
        try:
            page=browser.new_page(offline=True)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda request: online.append(request.url) if request.url.startswith("http") else None)
            for width in (1280,380,320,840,720):
                stats=run(page,file,dest,width,width==840)
                assert stats==dict(seen=185,miss=9)
                result["sizes"][width]=stats
        finally:
            browser.close()
    assert not errors and not online, (errors,online)
    result.update(errors=errors,external_requests=online,dark=840)
    (dest/"checked.json").write_text(json.dumps(result,indent=2),"utf8")
    print(result)

if __name__=="__main__":
    main(*sys.argv[1:])
