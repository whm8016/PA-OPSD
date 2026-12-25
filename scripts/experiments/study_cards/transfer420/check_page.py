"""Offline reader smoke and exhaustive row checks."""
import sys,shutil
from playwright.sync_api import sync_playwright
from .retrieve import OUT,save,read
def test(d,dest):
    with sync_playwright() as pl:
        b=pl.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
        page=b.new_page(viewport={'width':1160,'height':850})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((d/'旧题匹配前后.html').resolve().as_uri())
        page.screenshot(path=str(dest/'desktop.png'),full_page=True)
        assert page.locator('main img:visible').count()==3
        cases=read(d/'teacher_only/train420.jsonl')
        actual=page.evaluate("""()=>D.cases.map(x=>{
            show(x.row);
            const t=document.querySelector('main');
            return [t.querySelector('h2').innerText,t.querySelector('.b h2').innerText,t.querySelectorAll('details details').length]
        })""")
        for (title,t,n),x in zip(actual,cases,strict=True):
            assert '#'+x['current'] in title and (('#'+x['selected']) if x['selected'] else '留空') in t
        assert sum(t[2] for t in actual)==len(read(d/'teacher_only/evidence.jsonl'))
        page.locator('#num').fill('263');page.locator('#go').click()
        assert '#1121' in page.locator('.b h2').inner_text()
        page.locator('#pick').select_option(label='补上')
        assert '219'==page.locator('#num').input_value()
        page.locator('#next').click()
        assert '319'==page.locator('#num').input_value()
        page.set_viewport_size({'width':390,'height':844})
        page.locator('main > details > summary').click()
        page.screenshot(path=str(dest/'mobile.png'),full_page=True)
        overflow=page.evaluate("""()=>D.cases.filter(x=>{
            show(x.row);document.querySelectorAll('details').forEach(e=>e.open=true);
            return document.documentElement.scrollWidth>innerWidth
        }).map(x=>x.row)""")
        assert not overflow,overflow[:12]
        assert not errors,errors[:3]
        b.close()
        save(dest/'passed.json',dict(build=d.name,cases=len(actual),details=sum(t[2] for t in actual),overflow=overflow,errors=errors))
        print('PASS',len(actual))
if __name__=='__main__':
    d=OUT/sys.argv[1];dest=OUT/sys.argv[2];dest.mkdir();shutil.copy2(__file__,dest/'check_page.py')
    try:test(d,dest)
    except Exception as e:save(dest/'failed.json',dict(error=repr(e)));raise
