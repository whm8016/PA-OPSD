"""Headless inspection of the generated, self-contained local report, with HTTP disabled."""
import sys,json
from pathlib import Path
from playwright.sync_api import sync_playwright
def check(report,destination):
    folder=report.parent
    dest=destination;dest.mkdir(exist_ok=False,parents=True)
    errors=[];checks=[]
    with sync_playwright() as play:
        browser=play.chromium.launch(headless=True)
        for w,h in ((1140,1020),(390,836)):
            page=browser.new_page(viewport=dict(width=w,height=h),offline=True)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda r:errors.append(r.url) if not r.url.startswith("file:") else None)
            page.goto(report.resolve().as_uri())
            page.wait_for_selector("#draft",timeout=5000)
            page.screenshot(path=dest/("w%d.png"%w),full_page=True)
            meta=json.loads(page.locator("#data").text_content())
            for a,records in meta["groups"].items():
                page.select_option("#arm",a)
                n=meta["meta"][a]["accepted"]
                for f,number in (("Y",n),("N",len(records)-n),("H",sum("历史" in x["kind"] for x in records)),
                              ("M",sum("数学" in x["kind"] for x in records)),
                              ("I",sum(bool(x.get("inside")) for x in records)),
                              ("R",sum("数学或条件错误" in x.get("check",{}).get("flags",[]) for x in records)),
                              ("U",sum("历史断言缺证" in x.get("check",{}).get("flags",[]) for x in records)),("*",len(records))):
                    page.select_option("#filter",f)
                    assert page.locator("#cases option").count()==number
                    if number==0:
                        assert not page.locator("#content").is_visible()
                        continue
                    if number>1:
                        page.click("#next");page.click("#prev")
                    assert page.locator("#prev").is_disabled()
                # Check every record without ever calling an external service.
                tests=page.evaluate("""() => {
                    const failures=[];
                    for(const x of info.groups[$('arm').value]){
                        $('cases').value=String(x.i);draw();
                        if($('draft').textContent!==x.claim.join('')||$('ce').textContent!==String(x.ce)||
                           $('kl').textContent!==String(x.kl)||$('decision').hidden===x.accepted||
                           $('proposal').textContent!==x.proposal||$('demo').textContent!==x.fallback||
                           (!!x.check!==!!$('evidence').textContent)||(x.check&&!$('evidence').textContent.includes(x.check.comments))||
                           $('safer').textContent!==(x.check?.suggested||'')||$('idea').hidden===!!x.check?.suggested||
                           (x.rationale&&!$('review').textContent.includes(x.rationale))||
                           document.documentElement.scrollWidth>innerWidth||$('content').hidden)failures.push(x.i);
                        if(x.accepted){
                          for(const [button,w] of [['onlyce',1],['onlykl',0],['equal',.5]]){
                            $(button).click();
                            const expected=(w*x.forces.ce+(1-w)*x.forces.kl)/4;
                            if(Number($('alpha').value)!==100*w||!$('trend').textContent.endsWith(expected.toFixed(6)))failures.push([button,x.i]);
                          }
                          $('alpha').value=33;$('alpha').dispatchEvent(new Event('input'));
                          if(!$('weighted').textContent.includes('CE 33%'))failures.push(['slider',x.i]);
                        }
                    }
                    return failures
                }""")
                assert not tests,(w,a,tests)
                page.click("summary")
                assert page.locator("#history").is_visible()
                page.click("summary")
                checks.append(dict(w=w,arm=a,n=len(records)))
                page.goto(report.resolve().as_uri()+f"#{a}-{len(records)}")
                page.wait_for_function("v=>document.querySelector('#arm').value===v[0]&&document.querySelector('#cases').value===v[1]",arg=[a,str(len(records)-1)])
                assert page.locator("#draft").text_content()=="".join(records[-1]["claim"])
            page.goto(report.resolve().as_uri()+"#ce-999")
            page.wait_for_function("()=>document.querySelector('#cases').value==='0'")
            assert page.locator("#arm").input_value()==next(iter(meta["groups"]))
            page.close()
        browser.close()
    assert not errors,errors
    with (dest/"verified.json").open("x") as f:json.dump(dict(cases=checks,errors=errors),f)
    print(checks)
if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
