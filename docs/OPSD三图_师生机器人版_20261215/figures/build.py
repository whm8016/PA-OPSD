from ink import *
from printfont import styles
import os
def draw(k,height,fn,page):
 art.clear();labels.clear()
 a(f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" xml:lang="zh-CN">')
 defs();box(0,0,1200,height);fn();a('</svg>')
 s='\n'.join(art)
 base=root/f'2-{k}'
 base.with_suffix('.svg').write_text(s,'utf-8')
 css=styles(s)
 page.set_content(f'<html lang="zh-CN"><style>{css}@page{{size:1200px {height}px;margin:0}}body{{margin:0}}svg{{display:block}} *{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}</style>'+s+'</html>')
 page.evaluate('document.fonts.ready')
 print(k,page.evaluate("""()=>{const a=[...document.querySelectorAll("text")], b=a.map(el=>el.getBoundingClientRect()),errors=[];
 for(let i=0;i<b.length;i++){let p=b[i];if(p.x<0||p.right>1200||p.top<0||p.bottom>document.querySelector('svg').getBoundingClientRect().bottom)errors.push(['edge',a[i].textContent,p.x,p.right,p.bottom]);
 for(let j=0;j<i;j++){let q=b[j],dx=Math.min(p.right,q.right)-Math.max(p.x,q.x),dy=Math.min(p.bottom,q.bottom)-Math.max(p.y,q.y);if(dx>1&&dy>5)errors.push([a[i].textContent,a[j].textContent,dx,dy])}}return errors}"""))
 for suf,sc in [('-proof','css'),('','device')]:
  page.screenshot(path=str(root/(base.name+suf+'.png')),scale=sc,clip={'x':0,'y':0,'width':1200,'height':height})
 raw=fitz.open(stream=page.pdf(prefer_css_page_size=True,print_background=True),filetype='pdf')
 pdf=fitz.open()
 assert len(raw)==1
 w=150*72/25.4
 dest=pdf.new_page(width=w,height=w*height/1200)
 dest.show_pdf_page(dest.rect,raw,0,keep_proportion=False)
 print('pdf images',len(dest.get_images()),'fonts',set(it[3] for it in dest.get_fonts()))
 pdf.save(base.with_suffix('.pdf'),deflate=True,garbage=4)
 pdf.close()
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROME_PATH','C:/Program Files/Google/Chrome/Application/chrome.exe'),headless=True)
 page=browser.new_page(viewport={'width':1200,'height':800},device_scale_factor=3)
 for k,H in enumerate([752,686,730],1):
  if (not sys.argv[1:] or str(k) in sys.argv) and 'fig'+str(k) in globals():draw(k,H,globals()['fig'+str(k)],page)
 browser.close()
