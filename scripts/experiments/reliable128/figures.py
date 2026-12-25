"""Offline HTML contact sheet, original question PNGs unmodified, and their provenance."""
from . import *
import re,html
from playwright.sync_api import sync_playwright
from PIL import Image
def main():
    ls=cases()
    dest=R/'figures01'
    dest.mkdir(exist_ok=True)
    d=Path('data/xes3g5m/official/XES3G5M/metadata/images')
    records={}
    for r in ls:
        for tag,body in [('current',r['header']),('history','\n'.join(r['history']))]:
            for ref in re.findall(r'question_\d+-image_\d+',body):
                p=d/(ref+'.png')
                with Image.open(p) as im:
                    w,h=im.size
                    im.verify()
                if ref not in records:
                    records[ref]=dict(name=ref,file=p.as_posix(),sha=sha(p),w=w,h=h,current=[],history=[])
                records[ref][tag].append(r['i'])
    table=sorted(records.values(),key=lambda v:(not v['current'],int(v['name'].split('_')[1].split('-')[0]),v['name']))
    assert len([v for v in table if v['current']])==22
    freeze(dest,'registry.json',table)
    body='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>128 人原始题图索引</title>
<style>body{margin:0;background:white;color:#213950;font:16px "Microsoft YaHei"}section{display:grid;grid-template-columns:repeat(4,1fr);width:1520px}figure{margin:0;border:1px solid #c1ccd5;height:275px;padding:8px;box-sizing:border-box}figcaption{font-size:15px}a{color:#154f87;text-decoration:none}img{display:block;margin:auto;max-width:345px;max-height:224px;object-fit:contain;width:100%;height:224px}</style>
<h1>128 人原始题图索引</h1><p>按当前题、历史题排序。点击图片查看原图。仅供核验，模型输入仍是占位符。</p>'''
    for j,v in enumerate(table):
        if j%16==0:body+='<section>'
        href='../../../../'+v['file']
        title=v['name'].split('question_')[1]+'　'+('当前题' if v['current'] else '历史题')
        body+=f'<figure id="{v["name"]}"><figcaption>{title}</figcaption><a href="{href}"><img src="{href}" alt="{title}"></a></figure>'
        if j%16==15 or j==len(table)-1:body+='</section>'
    file=dest/'原图索引.html'
    out=body+'</html>'
    if not file.exists():file.write_text(out,encoding='utf8')
    assert file.read_text(encoding='utf8')==out
    with sync_playwright() as api:
        b=api.chromium.launch(channel='chrome',headless=True)
        page=b.new_page(viewport={'width':1520,'height':1200})
        page.goto(file.resolve().as_uri())
        assert page.evaluate("[...document.images].every(e=>e.naturalWidth>0)")
        for j,k in enumerate(page.locator('section').all()):
            if not (dest/f'{j}.png').exists():k.screenshot(path=str(dest/f'{j}.png'))
        b.close()
    print('total',len(table))
if __name__=='__main__':main()
