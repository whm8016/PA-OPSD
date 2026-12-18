"""Offline UI and numeric checks for the explainer."""
from pathlib import Path
import math
from playwright.sync_api import sync_playwright
from .io import sha,use,read,write,lines,rows

def run(out):
    path=Path("docs/LongTutor_研究设计_20261218/从一道旧题理解AUC与蒸馏.html").resolve()
    source=read(use('explain_auc01','example.json'))
    case=source['case']
    assert source['n']==190 and case[0]['nll']>1.71
    assert read(use('distinguish01','summary.json'))['disjoint']==2
    events=rows(use('inventory01','events.jsonl'))
    labels=rows(use('inventory01','labels.jsonl'))
    assert {x['q']:labels[x['i']]['y'] for x in events if x['u']==270 and x['q'] in ('2293','2294')}=={'2293':0,'2294':1}
    errors=[];samples=[]
    with sync_playwright() as pp:
        b=pp.chromium.launch(channel='msedge',headless=True,args=['--disable-background-networking'])
        for width in (375,1300):
            tab=b.new_page(viewport={'width':width,'height':850},offline=True)
            tab.on('pageerror',lambda e:errors.append(str(e)))
            tab.goto(path.as_uri())
            tab.set_default_timeout(2500)
            assert not errors,errors
            assert not tab.evaluate('document.documentElement.scrollWidth>innerWidth')
            for h in tab.locator("a").evaluate_all('a=>a.map(e=>e.getAttribute("href"))'):
                assert (path.parent/h).is_file()
            def num(k):return float(tab.locator('#'+k).text_content())
            assert num('auc')==1 and abs(num('log')-case[0]['nll'])<.00005
            for p,r in [(90,.5),(97,0)]:
                tab.locator('#prob').fill(str(p))
                assert num('auc')==r
            tab.locator('#reset').click()
            tab.locator('#add').check()
            assert tab.locator('#extra').is_visible()
            assert abs(num('grad')+.65)<1e-6
            for prob,a in ((.3,0),(.95,.5),(.99,1)):
                tab.locator('#plus').fill(str(round(prob*100)))
                tab.locator('#alpha').fill(str(round(a*100)))
                def f(p):return -a*math.log(p)+(1-a)*(.9*math.log(.9/p)+.1*math.log(.1/(1-p)))
                delta=(f(prob+.000001)-f(prob-.000001))/.000002*prob*(1-prob)
                assert abs(delta-num("grad"))<.00006 and abs(f(prob)-num("loss"))<.00006
                samples.append(dict(width=width,prob=prob,a=a,grad=delta,loss=f(prob)))
            tab.locator('#pick').select_option('b')
            assert '2294' in tab.locator('#out').text_content()
            tab.locator('#has').uncheck()
            assert '禁止引用' in tab.locator('#out').text_content()
            tab.close()
        b.close()
    assert not errors
    lines(out/'samples.jsonl',samples)
    write(out/'checks.json',dict(html=sha(path),width=[375,1300],cases=len(samples),errors=errors))
    print('passed',len(samples))
