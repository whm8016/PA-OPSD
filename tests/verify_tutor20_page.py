"""Local HTML-only QA. Isolated headless Chromium, no profile, no network access."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,sys,re,hashlib

def check(page,link,width,out):
    page.set_viewport_size({"width":width,"height":1050})
    page.goto(link)
    page.wait_for_selector(".answer")
    group=page.locator("#right").input_value()
    assert page.locator("#where").inner_text()=="1 / 140"
    assert page.locator("#archive").locator(".event").count()==3
    def measure():
        sizes=page.evaluate("()=>[document.documentElement.scrollWidth,innerWidth,document.querySelector('.bod').scrollWidth,document.querySelector('.bod').clientWidth]")
        assert sizes[0]<=sizes[1]+1 and sizes[2]<=sizes[3]+2,sizes
    measure()
    page.screenshot(path=str(out/f"review_{width}.png"))
    page.locator("#next").click()
    assert page.locator("#student").inner_text().startswith("第 2 人")
    page.locator("#text").fill("NO_MATCH_ANYWHERE_1220")
    assert page.locator("#none").is_visible() and page.locator("#person").is_hidden()
    page.locator("#text").fill("")
    page.locator("#jump").select_option(index=139)
    assert page.locator("#student").inner_text().startswith("第 140 人")
    page.locator("#flip").click()
    assert page.locator("#left").input_value()==group
    page.locator("#original").click()
    assert page.locator("#right").input_value()==group
    if width==1300:
        info=page.evaluate("""()=>{
            let cells=0, tabs=0,visited=0;const root=document.getElementById('switch');
            const d=JSON.parse(document.getElementById('source').textContent);
            for (const tab of root.children) {
              if(tab.disabled)continue;
              tab.click();tabs++;
              const sel=tab.dataset.t;
              const tbody=document.getElementById('table').tBodies[0];
              if (!tbody.rows.length)throw Error('Empty selected tab');
              if(!['history','math'].includes(sel))continue;
              for(let i=0;i<tbody.rows.length;i++){
                 for(let j=1;j<tbody.rows[i].cells.length;j++){
                    const btn=tbody.rows[i].cells[j].querySelector('button');
                    if (!btn)continue;
                    const n=Number(btn.textContent);
                    btn.click();
                    if(n!==document.getElementById('jump').options.length)throw Error([i,j,n].join('/'));
                    cells++;
                 }
              }
            }
            document.getElementById('original').click();
            const jump=document.getElementById('jump');
            for(let i=0;i<d.cases.length;i++){
              jump.selectedIndex=i;jump.onchange();
              let l=document.getElementById('left').value, r=document.getElementById('right').value;
              let items=Array.from(document.querySelectorAll('.bod')).map(e=>e.textContent);
              if(items[0]!== (d.cases[i].records[l].content||'〈空稿〉') || items[1]!== (d.cases[i].records[r].content||'〈空稿〉')) throw Error('text changed');
              visited++
            }
            return {cells,tabs,visited}
        }""")
        assert info["cells"]>0 and info["visited"]==140
        return info

def main(source,place):
    page_file=Path(source).resolve(strict=True)
    assert page_file.name=="首答逐人对照.html" and page_file.is_relative_to(Path("outputs/pa_opsd").resolve())
    stage=Path(place)
    stage.mkdir(exist_ok=False,parents=True)
    stats=dict(source=hashlib.sha256(page_file.read_bytes()).hexdigest())
    errors=[];requests=[]
    with sync_playwright() as p:
        exe=next((s for s in [Path(p.chromium.executable_path),Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
                  Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")] if s.is_file()),None)
        browser=p.chromium.launch(executable_path=str(exe),headless=True,args=["--disable-background-networking"])
        try:
            page=browser.new_page(offline=True)
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.on("request",lambda r: requests.append(r.url) if r.url.startswith("http") else None)
            for width in (1300,736,360,320):
                result=check(page,page_file.as_uri(),width,stage)
                if result:stats.update(result)
            page.emulate_media(color_scheme="dark")
            stats["dark"]=check(page,page_file.as_uri(),830,stage) is None
        finally:browser.close()
    assert not errors and not requests,(errors,requests)
    stats.update(errors=errors,external_requests=requests,widths=[1300,736,360,320,830])
    (stage/"checked.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(stats)
if __name__=="__main__":main(*sys.argv[1:])
