"""Headless file-only integration check, on desktop and narrow layouts."""
from .common import *
import sys
from playwright.sync_api import sync_playwright
out=Path(sys.argv[1]);page=ROOT/sys.argv[2]/'index.html'
rep=read(ROOT/sys.argv[3]/'report.json')['paired']['metrics']
assert sha(page)==read(page.parent/'status.json')['sha']
dump(out/'config.json',dict(source=sha(Path(__file__)),page=sha(page),network=False))
with sync_playwright() as pw:
    chrome=pw.chromium.launch(headless=True)
    ctx=chrome.new_context(viewport={'width':1260,'height':915},device_scale_factor=1)
    ctx.set_offline(True)
    p=ctx.new_page();errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(page.resolve().as_uri(),wait_until='load')
    def check(n):
        assert p.locator('article:visible').count()==n and p.locator('#num').inner_text()==f'{n} / 140'
        assert p.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
    check(140);p.screenshot(path=str(out/'desktop.png'))
    cases={'gone':rep['risk']['down'],'added':rep['risk']['up'],'risk':140-rep['risk']['neither'],'both':rep['risk']['both']}
    for f,v in cases.items():
        p.locator('#risk').select_option(f);check(v)
    p.locator('#reset').click()
    p.locator('#find').fill('28');check(1)
    p.locator('#s28 .extra summary').first.click()
    assert p.locator('#s28 [data-arm=retain]').is_visible()
    p.locator('#reset').click();p.locator('#group').select_option('changed');check(67)
    p.locator('#group').select_option('reordered');check(24)
    p.locator('#group').select_option('identical');check(49)
    p.locator('#reset').click();p.locator('#change').select_option('up');check(rep['content']['up'])
    p.locator('#reset').click();p.set_viewport_size({'width':390,'height':844})
    p.locator('#find').fill('28');check(1)
    p.locator('#s28').evaluate("e=>e.scrollIntoView()")
    p.screenshot(path=str(out/'narrow.png'))
    p.locator('#find').fill('unmatched-string-75479');check(0)
    p.locator('#reset').click();check(140)
    assert not errors,errors
    dump(out/'status.json',dict(browser=chrome.version,total=140,filters=cases,errors=errors))
    chrome.close()
