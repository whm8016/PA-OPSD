"""Offline rendering, filtering, and claim-level audit under both possible scenarios."""
from playwright.sync_api import sync_playwright
from .io import rows,use,write,sha,read,lines

def run(out,book):
    path=use(book,'evidence.html').resolve()
    meta=read(use(book,'checks.json'))
    assert sha(path)==meta['html']
    errors=[];records=[]
    with sync_playwright() as p:
        b=p.chromium.launch(channel='msedge',headless=True,args=['--disable-background-networking'])
        for width,height in ((375,830),(1280,930),(320,700)):
            page=b.new_page(viewport=dict(width=width,height=height),offline=True)
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda req:errors.append(req.url) if not req.url.startswith('file:') else None)
            page.goto(path.as_uri());page.set_default_timeout(2400)
            def txt(k):return page.locator('#'+k).text_content()
            def check():
                assert not errors,errors
                assert not page.evaluate('document.documentElement.scrollWidth>innerWidth+1')
            check()
            assert '50' in txt('question') and '历史' not in txt('quoted') and '1161' not in txt('used')
            assert txt('hits')=='41 / 68' and txt('diag')=='回忆失败'
            page.locator('#check').check();assert '姐妹年龄' in txt('quoted')
            page.screenshot(path=str(out/f'original{width}.png'),full_page=True)
            page.locator('#try').click();check()
            assert '红白气球' in txt('quoted') and txt('diag')=='回忆失败'
            page.screenshot(path=str(out/f'alternative{width}.png'),full_page=True)
            page.locator('#check').uncheck()
            assert '气球' not in txt('quoted') and '1160' not in txt('used')
            page.locator('#rel').select_option('leaf');check()
            assert txt('nu')=='8' and txt('nn')=='151'
            page.locator('#filter').select_option('unknown')
            assert page.locator('#case option').count()==8
            page.locator('#prev').click();page.locator('#next').click()
            page.locator('#home').click();check()
            assert '50' in txt('question')
            if width==1280:
                checks=page.evaluate("""() => {
                let tests=0, rewrites=0, shown=0;
                for (const r of ['leaf','math','overlap']) for (const l of ['total','diagnosis','features']){
                  get('rel').value=r; get('view').value=l; menu();
                  if (pool.length!==280) throw Error('missing cases');
                  for(const p of pool){
                    u=p.u;
                    const s=p[r];
                    const z=s[l];
                    for(const variant of (z.alt?[false,true]:[false])){
                      for (const reveal of [false,true]){
                        get('check').checked=reveal;alt=variant;draw(); tests++;
                        const correct=variant?z.alt:s.value;
                        const v=get('used').textContent;
                        const match=s.old.findIndex(b=>v.endsWith(' '+b.q));
                        if(match!==-1){
                          shown++;
                          if(!reveal&&!z.options.every(x=>x[match]===correct[match]))throw Error('unverified fact');
                          if(correct[match]==='1'&&!get('quoted').textContent.includes('做对'))throw Error('missed success');
                          if(correct[match]==='0'&&!get('quoted').textContent.includes('没答对'))throw Error('false success');
                        }else if(reveal&&s.old.length)throw Error('skipped evidence');
                        if(variant)rewrites++;
                      }
                    }
                  }
                }
                return {tests,rewrites,shown};
                }""")
                print(checks)
                assert checks['tests']>=5040
            check();records.append(dict(width=width,height=height,errors=len(errors)));page.close()
        b.close()
    lines(out/'samples.jsonl',records)
    write(out/'checks.json',dict(**checks,errors=errors,api=0,source=meta['html'],book=book))
    print('passed',len(records))
