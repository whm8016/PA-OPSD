"""Check only the generated local HTML using the project's isolated headless test setup."""
import json
import re
import sys
from playwright.sync_api import sync_playwright
from . import R, dump, read, sha
from .view import payload


def check(tag,out):
    assert re.fullmatch("viewer[0-9]+",tag) and re.fullmatch("viewtest[0-9]+",out)
    home,target=R/tag,R/out
    target.mkdir()
    path=home/"逐题核对.html"
    cfg=read(home/"build.json")
    assert sha(path)==cfg["out"]
    real=payload(cfg["dev"],cfg["trial"])
    content=path.read_text("utf8").split("const db=",1)[1].split(";\nconst el=",1)[0]
    assert json.loads(content)==real
    with sync_playwright() as px:
        browser=px.chromium.launch(headless=True)
        page=browser.new_page(viewport=dict(width=1390,height=960))
        page.set_default_timeout(16000)
        errors=[]
        remote=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda req:None if req.url.startswith("file:") else remote.append(req.url))
        page.route("http**/*",lambda route:route.abort())
        page.goto(path.resolve().as_uri())
        assert not errors,errors
        assert "小明少了一个" in page.inner_text("#draft")
        assert page.locator("#draft mark").count()==2
        page.screenshot(path=target/"probe.png")
        page.locator("#draft .ref").first.click()
        assert "公开卡中有这道题" in page.inner_text("#source")
        assert "苹果" in page.inner_text("#source")
        page.locator('[data-j="123"]').click()
        assert "69.65%" in page.inner_text(".focus")
        page.select_option("#filter","double")
        assert "18 / 128" in page.inner_text("#count")
        page.select_option("#filter","better")
        assert "30 / 128" in page.inner_text("#count")
        page.fill("#find","虚构的搜索内容不存在于样本")
        assert "0 / 128" in page.inner_text("#count")
        page.click("#reset")
        page.fill("#idx","109")
        page.locator("#idx").press("Enter")
        page.locator("#idx").blur()
        assert "2.59%" in page.inner_text(".focus")
        page.click("#next")
        assert page.input_value("#idx")=="110"
        page.keyboard.press("ArrowLeft")
        assert page.input_value("#idx")=="109"
        page.set_viewport_size(dict(width=390,height=844))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=target/"mobile.png",full_page=True)
        page.set_viewport_size(dict(width=1390,height=960))
        served={}
        for section in ("probe","dev","fast"):
            if not real[section]:
                continue
            page.click('[data-tab="'+section+'"]')
            if section!="probe":
                former,after=page.input_value("#left"),page.input_value("#right")
                page.click("#swap")
                assert (page.input_value("#left"),page.input_value("#right"))==(after,former)
                page.click("#swap")
                assert page.locator("#compare tbody tr").count()==2
                def check_table(records):
                    for ix,name in enumerate([former,after]):
                        people=[x["replies"][name] for x in records]
                        text=[x["replies"][name] for x in records if not x["image"]]
                        row=page.locator("#compare tbody tr").nth(ix).locator("td").all_text_contents()
                        ns=[sum(x["flags"].startswith("M") for x in text),sum(x["step"] for x in text),
                            *(sum(x[k] for x in people) for k in ["assertion","grounded","cites","limit"])]
                        assert [int(x) for x in row[1:]]==ns,(name,ns,row)
                check_table(real[section])
                if section=="fast":
                    page.select_option("#filter","primary")
                    assert "74 / 128" in page.inner_text("#count")
                    check_table([x for x in real[section] if x["primary"]])
                else:
                    page.select_option("#filter","isolated")
                    assert "72 / 140" in page.inner_text("#count")
                    check_table([x for x in real[section] if x["isolated"]])
                page.click("#reset")
                page.fill("#idx","1")
                page.locator("#idx").press("Enter")
                page.locator("#idx").blur()
                page.set_viewport_size(dict(width=390,height=844))
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.set_viewport_size(dict(width=1390,height=960))
                page.screenshot(path=target/(section+".png"))
            served[section]=page.evaluate(r"""() => {
                let n=0;
                for(const x of db[tab]){
                    jump(x.i);
                    if(document.querySelectorAll('.old').length!==x.former.length)throw Error('history '+x.i);
                    if(onProbe()){
                        if(el('draft').textContent!==x.draft)throw Error('draft '+x.i);
                        const parts=Array.from(document.querySelectorAll('#draft mark'),m=>m.textContent);
                        if(JSON.stringify(parts)!==JSON.stringify(x.markers.map(m=>m.quote)))throw Error('spans '+x.i);
                        n++;
                    }else{
                        for(const k of Object.keys(x.replies)){
                            left.value=k;
                            render();
                            const ans=x.replies[k];
                            if(document.querySelector('.answer').textContent!==(ans.text||'〔空回答〕'))throw Error('body '+x.i+' '+k);
                            n++;
                        }
                    }
                }
                return n
            }""")
            assert served[section]==len(real[section])*(1 if section=="probe" else len(real[section][0]["replies"]))
            print(section,served[section],flush=True)
        if real["reread"]:
            page.goto(path.resolve().as_uri()+"#dev-5-M2u-M3")
            page.reload()
            assert (page.input_value("#idx"),page.input_value("#left"),page.input_value("#right"))==("5","M2u","M3")
            page.get_by_text("只改位置",exact=True).click()
            assert (page.input_value("#left"),page.input_value("#right"))==("M3","M4")
            assert "相关作答" in page.inner_text(".profile")
        assert not errors and not remote,(errors,remote)
        browser.close()
    dump(target/"verified.json",dict(page=sha(path),visible=served,source=sha(__file__),remote=remote,errors=errors))


if __name__=="__main__":
    check(*sys.argv[1:])
