"""Test the local report on desktop and phone widths. Read only the generated HTML."""
from playwright.sync_api import sync_playwright
from .ship import pin
from ...tutor_repair.task import digest,read,write,add,rows

def run(out,view,stage):
    path=pin(view,"逐人复测.html")
    checks=read(pin(view,"checks.json"))
    assert checks["sha"]==digest(path)
    raw=rows(pin(stage,"samples.jsonl"))
    errors=[]
    network=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="msedge",headless=True,args=["--disable-background-networking"])
        try:
            page=browser.new_page(viewport={"width":1360,"height":1000},offline=True)
            page.set_default_timeout(4800)
            page.on("request",lambda r:network.append(r.url) if not r.url.startswith("file:") else None)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto(path.resolve().as_uri())
            assert not errors,errors
            loc=page.locator
            choice=lambda sel,key:loc("#"+sel).select_option(key)
            jump=lambda mode:loc('[data-mode="'+mode+'"]').click()
            overflow=lambda:page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            def shot(key):
                assert not overflow(),key
                page.screenshot(path=str(out/(key+".png")),full_page=False)
            assert loc("#table tbody tr").count()==17
            assert "逐字相同" in loc("#twins").text_content()
            assert loc("#person").input_value()=="45" and loc("#partner").input_value()=="154"
            shot("desktop")
            page.screenshot(path=str(out/"reader.png"),full_page=True)
            grid=loc("#table tbody tr").evaluate_all("rs=>Object.fromEntries(rs.map(r=>[r.dataset.key,[Number(r.cells[1].innerText),Number(r.cells[9].innerText)]]))")
            assert grid=={k:[v["other"],v["same"]] for k,v in checks["matrix"].items()}
            verified=page.evaluate("""() => {
              let proof = [];
              for(const id of Object.keys(d.labels)){
                $('a').value=id;
                for(const r of d.people){
                  input(r);
                  const seen=Array.from(document.querySelectorAll('#source .facts .ok,#source .facts .no'),t=>t.textContent.split(' ')[0]);
                  if(JSON.stringify(seen)!==JSON.stringify(r.old.map(t=>t.split(']')[0].slice(1))))throw Error('historical order');
                  const rendered=document.querySelector('#pair .left .story').textContent;
                  if(rendered!==(r.models[id].draft||'〔空输出〕')) throw Error('text');
                  proof.push([id,r.i,rendered])
                }
              }
              return proof
            }""")
            assert len(verified)==len(raw)==884
            assert {(k,i):s for k,i,s in verified}=={(r["label"],r["i"]):r["draft"] for r in raw}
            jump("gift")
            assert "先问合计" in loc("#pair .left").inner_text()
            assert "未提合计" in loc("#pair .right").inner_text()
            jump("unit")
            assert "4块巧克力就相当于小青少了1份" in loc("#pair .left").inner_text()
            loc("#swap").click()
            assert loc("#b").input_value()=="g2_updated_42"
            jump("all")
            choice("q","other")
            choice("filter","up")
            assert loc("#person option").count()==19
            choice("filter","down")
            assert loc("#person option").count()==4
            choice("filter","copy")
            assert loc("#none").is_visible()
            loc("#clear").click()
            assert loc("#person option").count()==52
            loc("#next").click()
            assert loc("#person").input_value()=="154"
            loc("#prev").click()
            choice("q","other")
            choice("past","no")
            assert loc("#person option").count()==30
            choice("metric","strict")
            assert "30" in loc("#summary").text_content()
            jump("place")
            loc("#prep summary").click()
            choice("ord","reverse")
            choice("extra","donor")
            assert loc("#demo .story").inner_text()
            loc("#prep summary").click()
            for k,v in checks["matrix"].items():add(out/"samples.jsonl",dict(label=k,**v))
            page.set_viewport_size({"width":385,"height":850})
            for mode in ("gift","all","peer","unit","place"):
                jump(mode)
                assert not overflow(),mode
            page.evaluate("window.scrollTo(0,0)")
            shot("phone")
            loc("#pair").scroll_into_view_if_needed()
            shot("mobile-draft")
            assert not errors and not network,(errors,network)
        finally:
            browser.close()
    result=dict(n=len(raw),html=checks["sha"],errors=errors,network=network,counts=grid,source=stage,
                widths=[1360,385],api=0)
    write(out/"checks.json",result)
    print(result["n"],"reply texts checked, widths",result["widths"])
