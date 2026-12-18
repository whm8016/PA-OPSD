"""Check the two settings against the exact digit-level counterexample using offline Edge."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from .io import sha,read,rows,use,write,lines

def run(out,preview,fragment):
    path=Path(preview).resolve()
    actual=Path(fragment)
    txt=actual.read_text('utf8')
    assert chr(92)+'n' not in txt and chr(92)+'"' not in txt
    event=rows(use('cert01','samples.jsonl'))[193]
    m=event['math']
    assert event['pred']=='Recall Failure' and event['u']==614 and set(m['old'])==set(m['tag_swap'][0])
    assert m['value']=='10' and m['past']==['1161','1160']
    h=rows(use('clock01','samples.jsonl'))[613]['views']['E'][0]
    assert h[3:5]==[68,41]
    errors=[];tested=[]
    with sync_playwright() as pp:
        b=pp.chromium.launch(channel='msedge',headless=True,args=['--disable-background-networking'])
        for width in (320,736):
            page=b.new_page(viewport=dict(width=width,height=700),offline=True)
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(path.as_uri())
            tab=page.frame_locator('iframe')
            page.set_default_timeout(4500)
            node=tab.locator('#lt-evidence')
            node.wait_for(state='visible')
            assert node.evaluate('e=>e.scrollWidth<=e.clientWidth+1')
            for mode in (0,1,0):
                tab.locator('button').nth(mode).click()
                assert tab.locator('[data-result]').all_text_contents()==(['答错','答对'] if mode else ['答对','答错'])
                assert tab.locator('[data-use]').nth(mode).text_content()=='可以回顾'
                assert tab.locator('button[aria-pressed=true]').get_attribute('data-mode')==str(mode)
                if mode==1:node.screenshot(path=str(out/f'{width}.png'))
                tested.append(dict(width=width,mode=mode,record=event['u']))
            page.close()
        b.close()
    lines(out/'samples.jsonl',tested)
    assert not errors,errors
    write(out/'checks.json',dict(sha=sha(actual),preview=sha(path),cases=len(tested),errors=errors,api=0))
    print('OK',len(tested))
