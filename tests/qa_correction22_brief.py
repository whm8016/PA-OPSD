"""Local QA of the one-page PDF. Text and row values must be present in the rendered file."""
import json,sys,hashlib
from pathlib import Path
import pypdfium2 as pdf

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(folder):
    p=folder/"首答一页.pdf"
    v=json.loads((folder/"rendered.json").read_text("utf8"))
    assert sha(p)==v["pdf"] and sha(folder/"首答一页.html")==v["html"]
    assert all(sha(folder.parent/k/"verified.json")==val for k,val in v["sources"].items())
    doc=pdf.PdfDocument(p)
    assert len(doc)==1
    page=doc[0]
    w,h=page.get_size()
    assert abs(w-595.3)<2 and abs(h-841.9)<2
    tp=page.get_textpage()
    txt="".join(tp.get_text_range().split())
    need=["在线纠错","3.136","2.838","3.009","2.859","0.127","0.036","3.171","先","2019","2000","未测多轮"]
    checks={t:t in txt for t in need}
    assert all(checks.values()),checks
    png=folder/"page.png"
    assert not png.exists()
    page.render(scale=1.52).to_pil().save(png)
    info=dict(pages=1,size=[w,h],pdf=sha(p),html=v["html"],render=sha(folder/"rendered.json"),preview=sha(png),checks=checks)
    with (folder/"verified.json").open("x",encoding="utf8") as f:json.dump(info,f,ensure_ascii=False,indent=2)
    print(w,h,len(txt),p)

if __name__=="__main__":run(Path(sys.argv[1]))
