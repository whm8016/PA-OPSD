from playwright.sync_api import sync_playwright
from pathlib import Path
import sys,json
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
errors=[]
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
    page=b.new_page(viewport={'width':1280,'height':890})
    page.on('pageerror',lambda exc:errors.append(str(exc)))
    page.goto((src/'逐题核查.html').resolve().as_uri())
    print('errors',errors)
    assert not errors,errors
    print(page.locator('#stage').inner_text()[:230])
    assert '第 45 行' in page.locator('#stage').inner_text()
    page.screenshot(path=out/'intro.png')
    page.locator('#demos button').nth(1).click()
    assert '历史题 2189' in page.locator('#stage').inner_text()
    page.locator('.choices button').last.click()
    assert '此题当时答错' in page.locator('#stage').inner_text()
    page.locator('#demos button').nth(4).click()
    page.locator('#stage img').first.click()
    assert page.locator('dialog').is_visible()
    page.locator('dialog img').click()
    page.screenshot(path=out/'diagram.png')
    page.locator('#find').fill('3816')
    assert '历史题 3816' in page.locator('#stage').inner_text()
    page.locator('#find').fill('')
    stats={}
    for filt in ['yes','no','zero','mix','warn','all']:
        page.locator('#filter').select_option(filt)
        stats[filt]=page.locator('#list button').count()
    assert sum(stats[k] for k in ('yes','no','zero'))==stats['all']==420
    # Exercise every candidate, all no-history records, and compact layout.
    total=page.evaluate("""()=>{let count=0;for(const s of S){for(const a of s.candidate_ids.length?s.candidate_ids:[null]){
      n=s.row;o=a;render();let t=$('stage').innerText;
      if(t.includes('undefined')||t.includes('null')||!t.includes(s.current)||a&&!t.includes('历史题 '+a))throw Error(n+':'+o);
      count++ }}return count}""")
    page.set_viewport_size({'width':390,'height':820})
    page.locator('#demos button').nth(8).click()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors,errors
    print(total,stats)
    (out/'page_check.json').write_text(json.dumps(dict(cards=total,filters=stats,errors=errors)),encoding='utf8')
    b.close()
