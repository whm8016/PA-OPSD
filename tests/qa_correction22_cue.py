"""Check the rendered offline, local-only case reader against every underlying draft."""
from pathlib import Path
import hashlib, json, sys
from playwright.sync_api import sync_playwright

def run(file,folder,preview):
    folder.mkdir(parents=True,exist_ok=False)
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest==json.loads((file.parent/"verified.json").read_text("utf8"))["html"]
    errors=[];results=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=["--disable-gpu"])
        for w,h in [(1280,880),(390,844)]:
            page=browser.new_page(viewport={"width":w,"height":h},offline=True)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda q:errors.append(q.url) if not q.url.startswith("file:") else None)
            url=file.resolve().as_uri()
            page.goto(url)
            page.wait_for_function('()=>document.querySelector("#case").value==="106"')
            assert page.locator("#preview").is_visible()==preview
            assert page.locator("#omitted li").count()==6 and page.locator("#case option").count()==22
            assert page.locator("#wrong").text_content()=="14-122=108"
            assert page.locator("#righted").text_content()=="122-14=108"
            assert "下标 84" in page.locator("#local").text_content()
            page.screenshot(path=folder/f"main{w}.png",full_page=True)
            for num in (47,19,106):
                page.locator(f'#jumps [data-i="{num}"]').click()
                assert page.locator("#case").input_value()==str(num)
                assert page.locator(f'#jumps [data-i="{num}"]').get_attribute("aria-pressed")=="true"
            page.click("#next")
            assert page.locator("#case").input_value()=="108"
            page.click("#prev")
            assert page.locator("#case").input_value()=="106"
            page.click("#avg")
            assert "平均" in page.locator("#scale").text_content()
            page.click("#direction")
            assert "KL" in page.locator("#scale").text_content()
            page.goto(url+"#fit-3")
            page.wait_for_function('()=>document.querySelector("#case").value==="3"')
            page.goto(url+"#fit-999")
            page.wait_for_function('()=>document.querySelector("#case").value==="106"')
            page.locator("summary").first.click()
            assert page.locator("#draft").is_visible()
            page.locator("summary").nth(1).click()
            assert page.locator("#context").is_visible()
            page.click("#margin")
            page.screenshot(path=folder/f"expanded{w}.png",full_page=True)
            count=page.evaluate("""()=>{
              const m=[];
              for(const z of document.querySelectorAll("details"))z.open=true;
              let n=0;
              for(const x of all){
                $("case").value=String(x.i);
                $("case").dispatchEvent(new Event("change"));
                if($("draft").textContent!==x.left+x.wrong+x.right||$("proposal").textContent!==x.proposal||
                   $("pre").textContent!=="…"+x.context||!$("position").textContent.includes("ID "+x.local.oldId)||
                   !$("original").href.endsWith("#kl-"+x.i)||$("stem").textContent!==x.stem||
                   $("righted").textContent!==x.righted||$("quoted").textContent!==x.wrong)m.push(x.i);
                for(const key of ["avg","direction","margin"]){
                  $(key).click();
                  if($(key).getAttribute("aria-pressed")!=="true")m.push([x.i,key]);
                  const cards=Array.from(document.querySelectorAll(".method"));
                  if(cards.length!==3)m.push([x.i,"count"]);
                  for(let j=0;j<3;j++){
                    const box=cards[j],k=keys[j];
                    if(box.querySelector(".note").textContent!==x.teacher[k])m.push([x.i,k,"note"]);
                    if(x.measure){
                      const v=x.measure[k][key],node=box.querySelector(".value");
                      if(node.textContent!==signed(v,key==="direction"?5:3))m.push([x.i,k,key]);
                      if(key==="margin"&&!box.textContent.includes(pct(x.measure[k].new)))m.push([x.i,"prob"]);
                      if(key==="avg"&&!box.textContent.includes(signed(x.measure[k].total)))m.push([x.i,"length"]);
                      if(document.querySelectorAll("#student>div").length!==4)m.push([x.i,"student"]);
                    }
                    n++;
                  }
                  if(document.body.scrollWidth>innerWidth+1)m.push([x.i,key,"width",document.body.scrollWidth]);
                }
              }
              return {cases:all.length,tests:n,errors:m};
            }""")
            assert count["cases"]==22 and count["tests"]==198 and not count["errors"],count
            count.update(width=w)
            results.append(count)
            page.close()
        browser.close()
    assert not errors,errors
    with (folder/"verified.json").open("x") as f:
        json.dump(dict(results=results,preview=preview,document=digest,errors=errors),f,indent=2)
    print(digest,results)

if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),"--preview" in sys.argv)
