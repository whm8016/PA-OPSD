import sys
from . import *
from playwright.sync_api import sync_playwright
folder=D/sys.argv[1]
dest=folder/'逐条核查.html'
results=[]
with sync_playwright() as api:
    with api.chromium.launch(headless=True,channel='chrome') as browser:
        for width in (390,768,1360):
            page=browser.new_page(viewport={'width':width,'height':930})
            errors=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(dest.resolve().as_uri())
            assert '七边形' in page.inner_text('#content')
            counts=page.eval_on_selector_all('#type option','xs=>xs.map(x=>x.textContent)')
            for i,n in enumerate([420,15,17,2,187,100,28,132,19,96,6,128,107,read(folder/'summary.json')['v2_minus_v1']['content']['loss'],3]):
                page.select_option('#type',index=i)
                assert page.inner_text('#count')=='1 / '+str(n)
            for i,token in ((367,'同一时间戳'),(391,'七边形'),(240,'结果: 错误'),(327,'方块'),(120,'原图核查'),(420,'原图核查'),(408,'选项')):
                page.fill('#num',str(i));page.click('#jump')
                assert token in page.inner_text('#content')
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
                if i in (120,420,408):
                    page.wait_for_function('Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)')
                    if width==1360 and i in (120,420):page.locator('#content img').first.screenshot(path=str(folder/('figure'+str(i)+'.png')))
            page.click('#prev');assert page.input_value('#num')=='407'
            page.click('#next');assert page.input_value('#num')=='408'
            page.fill('#find','并不存在的任意测试字串')
            assert page.inner_text('#count')=='无结果'
            page.click('[data-i="391"]')
            assert page.input_value('#num')=='391'
            assert not errors,errors
            results.append(dict(width=width,counts=counts,errors=errors))
            page.close()
dump(folder/'browser.json',dict(results=results,html=sha(dest)))
print('Passed', len(results))
