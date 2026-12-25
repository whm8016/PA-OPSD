"""Numerical smoke check of the local, offline loss explorer against the full-vocabulary audit."""
import json,sys,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright


def run(src,folder):
    folder.mkdir()
    html=src/"一个词的三种方向.html"
    receipt=json.loads((src/"verified.json").read_text("utf8"))
    assert hashlib.sha256(html.read_bytes()).hexdigest()==receipt["html"]
    data=src.parent/"directions01"
    assert receipt["source"]==hashlib.sha256((data/"verified.json").read_bytes()).hexdigest()
    rows=[json.loads(x) for x in (data/"cases.jsonl").read_text("utf8").splitlines()]
    rows=[x for x in rows if x["test"]=="action"]
    errors=[];screens=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        for w,h in [(1280,970),(390,844)]:
            page=browser.new_page(viewport=dict(width=w,height=h),offline=True)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda x:errors.append(x.url) if not x.url.startswith("file:") else None)
            page.goto(html.resolve().as_uri()+"#fit-60")
            assert not errors,errors
            assert page.locator("#select").input_value()=="59"
            assert page.locator("#old").text_content()=="刚才" and page.locator("#new").text_content()=="先"
            assert page.locator("#select option").count()==36
            page.screenshot(path=folder/f"full{w}.png",full_page=True)
            page.locator("#different").check()
            assert page.locator("#select option").count()==6
            page.click("#next")
            assert page.locator("#select").input_value()=="80"
            page.click("#back")
            assert page.locator("#select").input_value()=="59"
            page.locator("#different").uncheck()
            page.click('[data-w="0"]')
            assert page.locator(".track strong").all_text_contents()==["+0.03954","−0.07214","−0.00138"]
            page.click('[data-w="100"]')
            assert page.locator(".track strong").all_text_contents()==["+0.13210"]*3
            page.click('[data-w="50"]')
            page.locator("#scale input").check()
            assert page.locator("#all tr").last.locator("td").all_text_contents()==["对称 JS","30","6","0"]
            page.locator("summary").nth(1).click()
            assert page.locator("#formula").is_visible()
            check=page.evaluate("""(refs)=>{
              const read=id=>document.getElementById(id),emit=(id,ev)=>read(id).dispatchEvent(new Event(ev));
              const data=JSON.parse(read("data").textContent),bad=[];
              const get=x=>Math.abs(x)<=1e-10?'0':(x>0?'+':'−')+(Math.abs(x)<1e-5?Math.abs(x).toExponential(2):Math.abs(x).toFixed(5));
              for(const c of ['generic','teacher','feedback']){
                  read('cond').value=c;emit('cond','change');
                  for(const z of refs){
                      read('select').value=z.i;emit('select','change');
                      if(read('pre0').textContent!==read('pre1').textContent||read('new').textContent!==z.new.replaceAll(" ","␣"))bad.push(z.i);
                      if(document.documentElement.scrollWidth>window.innerWidth)bad.push(['wide',z.i]);
                      const m=z.per[c].measures;
                      for(const x of [false,true]){
                          read('match').checked=x;emit('match','change');
                          for(const weight of [0,23,50,100]){
                              read('range').value=weight;emit('range','input');
                              const actual=Array.from(document.querySelectorAll('.track strong'),x=>x.textContent);
                              const need=['forward','reverse','js'].map(k=>{
                                 if(weight===50)return get(m[k][x?'matched':'mix']);
                                 const g=m[k].gain*(x?m.forward.norm/m[k].norm:1);
                                 return get(g*(1-weight/100)+z.per[c].ce*weight/100)
                              });
                              if(JSON.stringify(actual)!==JSON.stringify(need))bad.push([z.i,c,weight,actual,need])
                          }
                      }
                  }
              }
              return bad.slice(0,10);
            }""",rows)
            assert not check,check
            screens.append(dict(width=w,cases=len(rows),conditions=3,scales=2,weights=4,terms=3))
            page.close()
        browser.close()
    assert not errors,errors
    (folder/"verified.json").write_text(json.dumps(dict(screens=screens,errors=errors,html=receipt["html"]),indent=2),"utf8")
    print(screens)


if __name__=="__main__":run(*map(Path,sys.argv[1:]))
