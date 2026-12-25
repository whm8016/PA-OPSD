"""Isolated headless test of local artifact; no network, user app or profile."""
from .common import *
from playwright.sync_api import sync_playwright
def run(out,stage):
    doc=use(stage,'教师原稿.html')
    assert sha(doc)==read(use(stage,'info.json'))['sha']
    tests=[]
    with sync_playwright() as pw:
        brow=pw.chromium.launch(headless=True)
        try:
            context=brow.new_context(offline=True,viewport={'width':1340,'height':1050})
            context.route("https://**", lambda r:r.abort())
            page=context.new_page();errors=[]
            page.on('pageerror',lambda ex:errors.append(str(ex)))
            page.goto(doc.absolute().as_uri())
            for mode in ['begin','base','turn','raw']:
                page.locator('[data-key="'+mode+'"]').click()
                count=page.locator('#pick option').count()
                assert count==(32 if mode in ('begin','base') else 96)
                assert page.locator('#group article').count()==3
                def layout():return page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                assert layout()
                tests.append(dict(mode=mode,n=count))
                page.locator('#next').click();page.locator('#prev').click()
                if mode=='begin':page.screenshot(path=str(out/'start.png'),full_page=True)
            page.select_option('#layer','e');assert page.locator('#pick option').count()==37
            page.select_option('#filter','conflict');assert page.locator('#pick option').count()==4
            page.screenshot(path=str(out/'contrast.png'),full_page=True)
            page.select_option('#filter','retract');assert page.locator('#empty').is_visible()
            page.locator('[data-key="begin"]').click()
            page.set_viewport_size({'width':390,'height':845})
            page.locator('summary').click();assert layout() and page.locator('#history').is_visible()
            assert not errors,errors
            lines(out/'samples.jsonl',tests)
            write(out/'verified.json',dict(source=stage,engine=brow.version,offline=True,errors=errors,steps=0,api=0))
        finally:brow.close()
