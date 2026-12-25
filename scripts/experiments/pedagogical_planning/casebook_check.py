"""Exercise each case and each control at desktop and phone widths, offline."""
from .common import *
from playwright.sync_api import sync_playwright
def run(out,step):
    m=load(pin(step,root=NEW));page=pin(step,'从状态到讲解.html',NEW)
    assert sha(page)==m['file'] and sha(NEW/step/'code/casebook.html')==m['template']
    g=rows(pin(step,'samples.jsonl',NEW))
    assert len(g)==24
    outside=[];errors=[];checks=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        for w,h in [(1360,980),(390,844)]:
            p=browser.new_page(viewport={'width':w,'height':h},offline=True)
            p.on('pageerror',lambda exc:errors.append(str(exc)))
            p.on('request',lambda r:outside.append(r.url) if not r.url.startswith('file:') else None)
            p.goto(page.as_uri(),wait_until='domcontentloaded')
            assert not errors,errors
            assert p.locator('#user').input_value()=='569' and p.locator('#user option').count()==21
            assert p.locator('#question button').count()==3
            def click(k,v):p.locator('button[data-k="'+k+'"][data-v="'+str(v)+'"]').click()
            click('uid',689);assert p.locator('#user').input_value()=='689'
            p.locator('#next').click();p.locator('#prev').click()
            assert p.locator('#user').input_value()=='689'
            click('proto','single');click('compare','high')
            assert p.locator('#content').inner_text().count('假设高值')>=2
            click('proto','multi');click('compare','total')
            click('uid',569)
            for j,n in enumerate([21,21,19,19]):
                click('tab',j)
                assert p.locator('#user option').count()==n
                assert p.locator('#user').input_value()=='569'
                if j==2:click('help','A')
                if j==3:assert p.locator('.scale').count()==3
                p.evaluate('window.scrollTo(0,0)')
                p.screenshot(path=out/(str(w)+'_'+str(j)+'.png'),full_page=w>900)
            # Test the complete control grid, including no available card and no covered relation cases.
            views=p.evaluate("""() => {
            const results=[];
            for(tab=0;tab<4;tab++){
             for(const a of people()){
              uid=a.u;
              for(const i of tab===0?['single','multi']:['multi']){
               proto=i;
               for(const b of tab===0?['total','other','none','low','high']:['total']){
                compare=b;
                for(const d of tab===2?['A','H']:['H']){
                 help=d;render();
                 const node=document.querySelector('#content'),txt=node.innerText;
                 const size=document.body.scrollWidth;
                 const bad=txt.includes('undefined')||txt.includes('NaN')||txt.includes('[object Object]');
                 const number=node.querySelectorAll('article').length;
                 const exact=tab===0?(node.querySelectorAll('article .quote')[0].textContent===a.plans[i].own.math&&
                     node.querySelectorAll('article .quote')[1].textContent===a.plans[i][b].math):
                    tab===2?(node.querySelectorAll('article .quote')[3].textContent===a.conditions['structure_'+d].math):
                    tab===3?txt.includes(a.clause.anchor):true;
                 results.push({tab,uid,i,b,d,size,bad,number,exact});
                }
               }
              }
             }
            }
            return results;
            }""")
            assert len(views)==288,len(views)
            for x in views:
                assert x['size']<=w and not x['bad'] and x['exact'],x
                if x['tab'] in [0,3]:assert x['number']==2,x
                if x['tab']==2:assert x['number']==4,x
                checks.append(dict(**x,width=w))
            if len(m['groups'])==4:
                click('tab',4)
                assert p.locator('#user option').count()==19
                p.locator('#user').select_option('569')
                click('uid',689);click('lexTask','use');click('lexEvidence','hidden');click('lexVar','order')
                assert '【？】' in p.locator('#content').inner_text()
                click('lexTask','help');click('lexVar','base');click('lexScore','own')
                p.evaluate('window.scrollTo(0,0)')
                p.screenshot(path=out/(str(w)+'_help.png'),full_page=True)
                click('lexTask','use');click('lexEvidence','own')
                assert '与记录冲突' in p.locator('#content').inner_text()
                assert '正误冲突，只保留本题讲解' in p.locator('#content').inner_text()
                p.screenshot(path=out/(str(w)+'_evidence.png'),full_page=True)
                extra=p.evaluate("""() => {
                 const g=[];
                 tab=4;
                 for(const a of people()){
                  uid=a.u;
                  for(const f of ['help','use'])for(const v of ['base','swap','words','order']){
                   for(const arm of f==='help'?['own','total','other','recent','high','low']:['own','hidden','none']){
                    lexVar=v;lexTask=f;
                    if(f==='help')lexScore=arm;else lexEvidence=arm;
                    render();
                    const text=document.querySelector('#content').innerText;
                    const q=a.lex.results[f][v+'_'+arm];
                    const choice=Array.from(document.querySelectorAll('article h2')).map(it=>it.textContent);
                    const proper=['short','long'].every((t,i)=>choice[i]===(q[t].winner==='?'?'并列':a.options[f][v][q[t].winner][t]));
                    const comp=Array.from(document.querySelectorAll('.finalstep')).map(it=>it.textContent);
                    const actual=(f==='help'?[a.lex.conditional[arm].short,a.lex.conditional[arm].long]:
                                [a.lex.portable.short_both.shown,a.lex.portable.short_help.shown]);
                    const exact=comp.length===2&&actual.every((t,i)=>comp[i]===t)&&proper;
                    const bad=text.includes('NaN')||text.includes('undefined')||text.includes('[object Object]');
                    g.push({tab,uid,f,v,arm,size:document.body.scrollWidth,bad,exact});
                   }
                  }
                 }
                 return g;
                }""")
                assert len(extra)==684
                for x in extra:
                    assert x['size']<=w and not x['bad'] and x['exact'],x
                    checks.append(dict(**x,width=w))
            p.close()
        browser.close()
    assert not errors and not outside,(errors,outside)
    dump(out/'samples.jsonl',checks)
    write(out/'verified.json',dict(stage=step,people=len(g),views=len(checks),external=0,errors=0,api=0,updates=0))
    print(len(checks),'screen configurations checked')
