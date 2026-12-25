"""Replay the UI offline on all students and contrasts."""
from playwright.sync_api import sync_playwright
import sys
from .panel import root,sha,dump
src=root/sys.argv[1]/'教师端五组对照.html'
out=root/sys.argv[2];out.mkdir()
with sync_playwright() as p:
    b=p.chromium.launch(executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe",headless=True)
    page=b.new_page(viewport={'width':1340,'height':900})
    errors=[]
    page.on('pageerror',lambda exc:errors.append(str(exc)))
    page.goto(src.resolve().as_uri())
    counts={}
    for name,width in [('desktop',1340),('mobile',390)]:
        page.set_viewport_size({'width':width,'height':900})
        page.reload()
        page.screenshot(path=out/(name+'.png'),full_page=True)
        counts[name]=page.evaluate("""() => {
         let n=0
         for(const [i,r] of d.rows.entries()) for(const k of d.versus){
          who.selectedIndex=i;mode.value=k;show()
          const extra=[...document.querySelectorAll('#probe .quoteMore')].map(t=>t.textContent)
          if(JSON.stringify(extra)!==JSON.stringify([r.extra.T,r.extra.S,r.extra.U].filter(Boolean)))throw Error('probe')
          const quotes=[...document.querySelectorAll('.quote')].map(t=>t.textContent)
          if (quotes[0]!==r.views[k[2]].content || quotes[1]!==r.views[k[0]].content || document.documentElement.scrollWidth>innerWidth)
              throw Error(r.row+' '+k)
          n++
         }
         document.querySelectorAll("details").forEach(t=>t.open=true)
         if(document.documentElement.scrollWidth>innerWidth || document.querySelectorAll("#prior > .box").length!==6)throw Error('layout')
         return n
        }""")
    b.close()
assert set(counts.values())=={336} and not errors
dump(out/'verified.json',dict(checks=counts,errors=errors,sha=sha(src)))
print(counts)
