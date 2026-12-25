"""Exercise all static and within-student controls offline, including suppressed positive evidence."""
from .common import *
from playwright.sync_api import sync_playwright
def run(out,stage):
    record=load(pin(stage,root=NEW));source=pin(stage,'教学第一步.html',NEW)
    assert record['file']==sha(source) and record['layout']==sha(NEW/stage/'code/focus_board.html')
    errors=[];network=[];checked=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        for w,h in [(1320,940),(390,844),(320,716)]:
            p=browser.new_page(viewport={'width':w,'height':h},offline=True)
            p.on('pageerror',lambda err:errors.append(str(err)))
            p.on('request',lambda r:network.append(r.url) if not r.url.startswith('file:') else None)
            p.goto(source.as_uri(),wait_until='domcontentloaded')
            assert not errors and not network,(errors,network)
            assert p.locator('#q').input_value()=='2287' and p.locator('#q option').count()==20
            assert p.locator('#pupil option').count()==19 and p.locator('.core').count()==3
            p.screenshot(path=out/f'{w}_math.png',full_page=True)
            p.locator('[data-v="U"]').click()
            assert '澄清保留' in p.locator('#compare').inner_text()
            p.locator('[data-v="H"]').click()
            p.locator('#q').select_option('245')
            assert '训练题没有开发学生读数' in p.locator('#meta').inner_text()
            p.locator('[data-view="students"]').click()
            assert p.locator('#pupil').input_value()=='569'
            p.locator('#pupil').select_option('683')
            p.locator('[data-v="short"]').click()
            p.locator('#other').select_option('other')
            assert '通过' in p.locator('#compare').inner_text() and p.locator('.history').count()==2
            p.evaluate('scrollTo(0,0)')
            p.screenshot(path=out/f'{w}_evidence.png',full_page=True)
            p.locator('[data-view="steps"]').click()
            assert p.locator('#q').input_value()=='2431'
            report=p.evaluate("""()=>{
             const views=[];
             const check=(mode,who,ok,detail)=>{
                 const text=id('compare').innerText;
                 const size=document.documentElement.scrollWidth;
                 views.push({mode,who,ok,size,detail,clean:!text.includes('undefined')&&!text.includes('[object Object]')&&!text.includes('NaN')});
             };
             for(const q in data.items)for(const l of 'AHU')for(const f of 'SFW'){
                 Object.assign(prefs,{view:'steps',q,level:l,follow:f});render();
                 const item=data.items[q],v=Array.from(document.querySelectorAll('.core')).map(x=>x.textContent);
                 const a=['O','C','L'].map(k=>item.steps[l+k+'XN'+f]);
                 const ok=v.length===3&&v.every((t,i)=>t===a[i].body)&&id('problem').textContent===item.question&&
                     (l==='U'? !id('common'):id('common').textContent===a[0].core&&a.every(t=>t.core===a[0].core));
                 check('steps',q,ok,l+f);
             }
             for(const uid in data.students)for(const s of ['short','long'])for(const k of ['total','other','recent','low','high']){
                 Object.assign(prefs,{view:'students',pupil:uid,style:s,other:k});render();
                 const g=data.students[uid][s],x=[g.own,g[k]],texts=Array.from(document.querySelectorAll('.core'));
                 const old=Array.from(document.querySelectorAll('.prior'));
                 const headers=Array.from(document.querySelectorAll('.history'));
                 const headOk=x[0].header===x[1].header?headers.length===1&&(!x[0].header||headers[0].textContent===x[0].header):
                     headers.length===2&&headers.every((t,i)=>x[i].header?t.textContent===x[i].header:t.textContent.includes('省去历史引导'));
                 const ok=texts.length===2&&texts.every((t,i)=>t.textContent===x[i].body)&&old.every((t,i)=>t.textContent===x[i].prior)&&
                  id('problem').textContent===data.items[data.students[uid].q].question&&headOk&&
                  document.querySelector('.delta').textContent===data.counts[s][k].changed+' / 19';
                 check('state',uid,ok,s+'_'+k);
             }
             return views;
            }""")
            assert len(report)==370
            for v in report:
                assert v['ok'] and v['clean'] and v['size']<=w,(w,v)
                checked.append(dict(width=w,**v))
            p.close()
        browser.close()
    assert not errors and not network,(errors,network)
    dump(out/'samples.jsonl',checked)
    summary=dict(stage=stage,checks=len(checked),screens=[1320,390,320],errors=len(errors),external=len(network),api=0,updates=0)
    write(out/'verified.json',summary)
    print(summary)
