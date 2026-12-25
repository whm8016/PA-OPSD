"""Read every page of the Word PDF export and fingerprint its body excluding running header and footer."""
from pathlib import Path
import sys,json,hashlib,re,unicodedata
import pypdfium2 as pdfium
def load(p):return json.loads(p.read_text('utf-8-sig'))
def hashval(data):return hashlib.sha256(data).hexdigest()
def scan(out,source):
    file=out.parent/source/'render.pdf'
    meta=load(file.parent/'verified.json')
    assert hashval(file.read_bytes())==meta['render'].lower()
    pdf=pdfium.PdfDocument(file)
    assert len(pdf)==meta['pages']
    seq=[];heads=[]
    for i,page in enumerate(pdf,1):
        width,height=page.get_size()
        t=page.get_textpage()
        body=t.get_text_bounded(0,45,width,height-45)
        normalized=''.join(unicodedata.normalize('NFKC',body).split())
        # Native text and rendered body are verified independently.
        bitmap=page.render(scale=.75,crop=(0,34,0,34),grayscale=True)
        img=bitmap.to_pil()
        seq.append(dict(page=i,width=width,height=height,text=hashval(normalized.encode()),n=len(normalized),
                        image=hashval(img.tobytes()),first=normalized[:40]))
        if 'V4' in normalized[:100] and ('五组' in normalized[:100] or '历史' in normalized[:100] or '核验' in normalized[:100]):
            heads.append(i)
        if i in (376,377,378,379,380,381) or i in heads:
            page.render(scale=1.4).to_pil().save(out/f'p{i}.png')
            (out/f'p{i}.txt').write_text(body,'utf8')
        t.close();bitmap.close();page.close()
        if i%50==0: print('rendered',i,flush=True)
    pdf.close()
    (out/'pages.json').write_text(json.dumps(seq,ensure_ascii=False,indent=1),'utf8')
    return seq,heads
def main(out,source,baseline=None):
    seq,heads=scan(out,source)
    info=dict(pages=len(seq),heads=heads,manifest=hashval((out/'pages.json').read_bytes()))
    if baseline:
        before=load(out.parent/baseline/'pages.json')
        n=len(seq)-len(before)
        assert 1<=n<=5
        prior=seq[:377]+seq[377+n:]
        text=[];images=[]
        for a,b in zip(before,prior,strict=True):
            if a['text']!=b['text']:text.append(a['page'])
            if a['image']!=b['image']:images.append(a['page'])
        info.update(old=len(before),delta=n,old_text_differences=text,old_pixel_differences=images)
    (out/'verified.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),'utf8')
    print(info)
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
