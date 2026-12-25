"""Verify same-person responses, historical marks, navigation and offline rendering."""
import sys,json,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright

def run(src,dest):
    dest.mkdir()
    receipt=json.loads((src/"verified.json").read_text("utf8"))
    html=src/"两轮原答.html"
    assert receipt["html"]==hashlib.sha256(html.read_bytes()).hexdigest()
    expected=[json.loads(l) for l in (src/"people.jsonl").read_text("utf8").splitlines()]
    checks=[];err=[]
    with sync_playwright() as p:
        b=p.chromium.launch(headless=True)
        for w,h in [(1280,960),(390,844)]:
            page=b.new_page(viewport=dict(width=w,height=h),offline=True)
            page.on("pageerror",lambda e:err.append(str(e)))
            page.on("request",lambda r:err.append(r.url) if not r.url.startswith("file:") else None)
            page.goto(html.resolve().as_uri()+"#dev-139")
            assert json.loads(page.locator("#data").text_content())==expected
            assert page.locator("#list").input_value()=="138",err
            page.screenshot(path=dest/f"screen{w}.png",full_page=True)
            page.click("#drop")
            assert page.locator("#hist .old").count()==len(expected[138]["history"])
            page.locator("article summary").first.click()
            assert page.locator("article .judge p").first.is_visible()
            page.click("#next")
            assert page.locator("#list").input_value()=="139" and page.locator("#next").is_disabled()
            page.click("#back")
            page.fill("#find","xyz没有这道题")
            assert page.locator("#one").is_hidden()
            page.fill("#find","3816")
            assert page.locator("#list option").count()==8
            page.fill("#find","")
            for what,n in [("all",140),("image",54),("text",86)]:
                page.select_option("#kind",what)
                assert page.locator("#list option").count()==n
                for pick,arm,t in [("fixed","ce","gone"),("new","ce","added"),("mx","mix","gone"),("mn","mix","added")]:
                    page.select_option("#pick",pick)
                    group=receipt["changes"][arm]["subsets"]
                    total=group["all"][t]["n"]
                    assert page.locator("#list option").count()==(total-group["text"][t]["n"] if what=="image" else group[what][t]["n"])
                page.select_option("#pick","all")
            page.select_option("#kind","all")
            errors=page.evaluate("""() => {
                const failures=[];
                for(const x of rows){
                    $("list").value=String(x.i);draw()
                    const data=[...document.querySelectorAll("article")];
                    if(data.length!==4||!$("more").href.endsWith("#dev-"+(x.i+1))||!location.hash.endsWith("-"+(x.i+1)))failures.push(x.i);
                    if(document.documentElement.scrollWidth>window.innerWidth)failures.push("overflow"+x.i)
                    for(const [j,k] of ["demo","ce","jointdk","mix"].entries()){
                       const r=x.arms[k], article=data[j];
                       if(article.querySelector(".reply").textContent!==r.reply||!article.querySelector("small").textContent.startsWith(r.score.toFixed(2)))failures.push(k+x.i);
                       if(article.querySelectorAll(".judge p").length!==r.marks.length||
                          r.marks.some((m,n)=>article.querySelectorAll(".judge p")[n].textContent!==m.why))failures.push("marks"+x.i);
                    }
                }return failures;
            }""")
            assert not errors,errors
            checks.append(dict(width=w,n=len(expected),raw=4*len(expected)))
            page.close()
        b.close()
    assert not err,err
    (dest/"verified.json").write_text(json.dumps(dict(pages=checks,errors=err,html=receipt["html"]),indent=2),"utf8")
    print(checks)

if __name__=="__main__":run(*map(Path,sys.argv[1:]))
