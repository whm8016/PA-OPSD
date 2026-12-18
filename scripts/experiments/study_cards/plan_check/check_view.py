from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
base=Path(sys.argv[1])
with sync_playwright() as pw:
    b=pw.chromium.launch(channel='msedge',headless=True)
    t=b.new_page()
    errors=[]
    t.on('pageerror',lambda e:errors.append(str(e)))
    t.on('request',lambda r:errors.append(r.url) if not r.url.startswith('file:') else None)
    t.goto((base/'数学复核.html').resolve().as_uri())
    for width in (390,1320):
        t.set_viewport_size(dict(width=width,height=840))
        for k,n in [('change',8),('improve',3),('worse',3),('text',41),('same',45),('all',86)]:
            t.select_option('select',k)
            assert t.locator('article:visible').count()==n
            assert t.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
        t.fill('input','#70')
        assert t.locator('article:visible').count()==1
        assert '分配' in t.locator('article:visible').inner_text()
    assert not errors
    b.close()
print('6 filters, 2 widths, case 70. No external requests.')
