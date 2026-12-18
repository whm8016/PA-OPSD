"""Local offline browser smoke of the rendered artifact."""
from pathlib import Path
import sys,json
from playwright.sync_api import sync_playwright
root=Path('outputs/pa_opsd/tutor_spill_20261216_r1')
d=root/sys.argv[1]
out=root/sys.argv[2];out.mkdir()
target=d/'题号与教学原文.html'
n=len(json.loads((d/'totals.json').read_text('utf8'))['all']['arms'])
with sync_playwright() as p:
    b=p.chromium.launch(headless=True)
    page=b.new_page(viewport=dict(width=1200,height=880))
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(target.resolve().as_uri())
    assert page.locator('article').count()==n and page.locator('#who option').count()==18
    assert page.locator('#prev').is_disabled()
    page.locator('#next').click()
    assert page.locator('#person').inner_text().startswith('开发序号 14')
    page.locator('#prev').click()
    page.screenshot(path=str(out/'desktop.png'))
    page.locator('#scope').select_option('lost')
    assert page.locator('#who option').count()==26
    page.locator('#scope').select_option('all')
    assert page.locator('#who option').count()==140
    page.locator('#who').select_option(index=139)
    assert page.locator('#next').is_disabled()
    page.set_viewport_size(dict(width=380,height=840))
    assert page.evaluate('document.documentElement.scrollWidth')==380
    page.screenshot(path=str(out/'phone.png'))
    b.close()
    assert not errors,errors
    print('verified',n,18,26,140)
