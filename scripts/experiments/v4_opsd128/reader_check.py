"""Local render plus exhaustive text, navigation and score checks."""
from ..history_retrieval420.live_gpu import sha,read,rows,dump
from playwright.sync_api import sync_playwright
from pathlib import Path
import sys

def main(out,folder):
    here=out.parent/folder
    doc=here/'逐人对照.html'
    meta=read(here/'verified.json')
    assert sha(doc)==meta['sha']
    expected=rows(out.parent/meta['analysis']/'responses.jsonl')
    data={(x['i'],x['arm']):x for x in expected}
    claim_dir=meta.get('claims','-')
    claims={}
    if claim_dir!='-':
        raw=out.parent/claim_dir/'records.json'
        assert sha(raw)==read(raw.parent/'verified.json')['records']
        claims={(x['i'],x['arm']):x for x in read(raw)}
    repeats={}
    if meta.get('second','-')!='-':
        raw=out.parent/meta['second']/'records.json'
        assert sha(raw)==read(raw.parent/'verified.json')['records']
        repeats={(x['i'],x['arm']):x for x in read(raw)}
        assert repeats.keys()==claims.keys()
    def changed(i,arm):
        x,y=claims[i,arm],repeats[i,arm]
        return x['decision']!=y['decision'] or x['position']!=y['position']
    errors=[];requests=[];checks={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        for width in (390,1280):
            page=browser.new_page(viewport={'width':width,'height':900})
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:requests.append(r.url))
            page.goto(doc.resolve().as_uri())
            assert page.locator('article').count()==2 and not errors
            page.locator('#cardcount').click()
            seen=0
            for arm in meta['groups']:
                page.select_option('#right',arm)
                content=page.evaluate("""()=>data.cards.map(c=>{
                    idx=c.i;render();
                    if(document.documentElement.scrollWidth>innerWidth+1)throw new Error('overflow '+idx);
                    return [idx,document.querySelectorAll('article .answer')[1].textContent,
                        document.querySelectorAll('article strong')[1].textContent,document.querySelector('#public').textContent,
                        document.querySelectorAll('#history div').length,document.querySelectorAll('article')[1].textContent]})""")
                for num,text,mark,prompt,hist,article in content:
                    row=data[num,arm]
                    assert text==row['text'] and float(mark)==row['scores'][5]
                    assert prompt.startswith('当前题') and row['current'] in prompt and hist>=0
                    if claims:
                        x=claims[num,arm]
                        assert hist==len(x['history'])
                        if x['decision']!='N':
                            assert x['quote'] in article and (not x['evidence'] or x['evidence'] in article)
                        if repeats:
                            assert ('第二次复核有分歧' in article)==changed(num,arm)
                            y=repeats[num,arm]
                            if changed(num,arm) and y['decision']!='N':
                                assert y['quote'] in article and (not y['evidence'] or y['evidence'] in article)
                    seen+=1
                if claims:
                    left=page.locator('#left').input_value()
                    for k,code in (('wrong','W'),('reverse','R'),('newWrong','W')):
                        page.select_option('#filter',k)
                        assert page.evaluate('visible')==[i for i in range(1,141)
                            if claims[i,arm]['decision']==code and (k!='newWrong' or claims[i,left]['decision']!='W')]
                    page.select_option('#filter','switch')
                    assert page.evaluate('visible')==[i for i in range(1,141)
                        if claims[i,arm]['decision']=='W' and claims[i,left]['decision']=='F' and
                        claims[i,arm]['position']==claims[i,left]['position']]
                    if repeats:
                        page.select_option('#filter','dispute')
                        assert page.evaluate('visible')==[i for i in range(1,141) if changed(i,arm)]
                    page.select_option('#filter','all')
            assert seen==meta['rows']
            page.locator('#cardcount').click()
            for k in ('up','down','same','h','m','d','pending','stop','all'):
                page.select_option('#filter',k)
                n=page.evaluate('visible.length')
                assert 0<=n<=140 and page.locator('#main').is_visible()==bool(n)
            page.locator('#query').fill('zzzz-nomatch')
            assert page.locator('#none').is_visible()
            page.locator('#query').fill('')
            page.locator('#row').fill('1');page.locator('#row').press('Tab')
            page.locator('.next').first.click()
            assert page.locator('#row').input_value()=='2'
            page.locator('.prev').first.click()
            assert page.locator('#row').input_value()=='1'
            page.locator('#flip').click()
            page.locator('#flip').click()
            page.screenshot(path=out/f'view_{width}.png',full_page=True)
            if claims and 'S' in meta['groups'] and 'E' in meta['groups']:
                page.locator('#example102').click()
                assert page.locator('#row').input_value()=='102'
                assert page.locator('#left').input_value()=='S' and page.locator('#right').input_value()=='E'
                assert page.locator('article').last.locator('mark').text_content()==claims[102,'E']['quote']
                page.screenshot(path=out/f'case102_{width}.png',full_page=True)
                if 'B' in meta['groups']:
                    page.locator('#example66').click()
                    assert page.locator('#row').input_value()=='66' and page.locator('#right').input_value()=='B'
                    assert '达到上限' in page.locator('article').last.text_content()
            checks[width]=seen
            page.close()
        browser.close()
    assert not errors and all(x.startswith('file:') for x in requests)
    dump(out/'verified.json',dict(checked=checks,errors=errors,sha=meta['sha'],requests=len(requests),network=0))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
