"""Headless test of the local artifact. Block every external request."""
from .common import *
from playwright.sync_api import sync_playwright
def run(out,stage):
    v=load(pin(stage));p=pin(stage,'同题三稿.html')
    assert sha(p)==v['file']
    samples=rows(pin(stage,'samples.jsonl'));errors=[];outside=[];checks=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True)
        for w,h in [(1370,970),(390,844)]:
            pg=b.new_page(viewport={'width':w,'height':h},offline=True)
            pg.on('pageerror',lambda e:errors.append(str(e)))
            pg.on('request',lambda r:outside.append(r.url) if not r.url.startswith('file:') else None)
            pg.goto(p.as_uri(),wait_until='domcontentloaded')
            assert not errors,errors
            def count():return pg.locator('#person option').count()
            assert count()==140 and pg.locator('#person').input_value()=='569'
            assert pg.locator('.quote').count()==3 and pg.locator('#delta tr').count()==5
            assert [t.inner_text() for t in pg.locator('.score').all()]==['2','4','3']
            assert pg.locator('#others button').count()==3
            assert pg.locator('body').evaluate('(el)=>el.scrollWidth')<=w
            pg.screenshot(path=out/('case%d.png'%w),full_page=(w>1000))
            pg.locator('#others button[data-u="689"]').click()
            assert pg.locator('.self .score').inner_text()=='5'
            pg.locator('.self summary').click()
            assert pg.locator('.self details p').last.is_visible()
            pg.locator('#group').select_option('strict')
            assert count()==68
            pg.locator('#filter').select_option('total')
            assert count()==11
            pg.locator('#reset').click()
            pg.locator('#search').fill('2287');assert count()==3
            pg.locator('#search').fill('99999');assert count()==0 and pg.locator('#noresult').is_visible()
            pg.locator('#reset').click();pg.locator('#filter').select_option('missing');assert count()==5
            pg.locator('#reset').click()
            for name,n in [('switch_total',21),('switch_other',28),('AH',88),('image',54),('text',86),('support',87),('no_support',53)]:
                pg.locator('#group').select_option(name);assert count()==n
            pg.locator('#reset').click()
            views=pg.evaluate("""() => D.x.map(x=>{selected=x.u;render();return {u:x.u,copy:document.querySelectorAll('.quote').length,one:document.querySelectorAll('.self').length,score:document.querySelector('.self .score').textContent,scroll:document.body.scrollWidth}})""")
            for x,t in zip(views,samples,strict=True):
                assert x['u']==t['u'] and x['copy']==3 and x['one']==1
                assert x['scroll']<=w,(x,w)
            checks.extend(dict(**x,width=w) for x in views)
            pg.close()
        b.close()
    dump(out/'samples.jsonl',checks);assert not errors and not outside,(errors,outside)
    write(out/'verified.json',dict(stage=stage,n=len(checks),errors=errors,external=len(outside),api=0,page=sha(p)))
    print('tested',len(checks),'student views and all controls')
