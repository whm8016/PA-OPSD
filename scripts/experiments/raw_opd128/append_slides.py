"""Edit the one existing PowerPoint in place. Preview the inserted slides before saving."""
import sys, json, hashlib, zipfile, ctypes
from pathlib import Path
from xml.etree import ElementTree as XML
import win32com.client
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p):
    with zipfile.ZipFile(p) as z:
        assert not z.testzip()
        return {n: [t.text for t in XML.fromstring(z.read(n)).findall(".//{*}t")]
            for n in z.namelist() if n.startswith(("ppt/slides/slide","ppt/notesSlides/notesSlide")) and n.endswith(".xml")}

def main(out,mode):
    out=out.resolve()
    assert mode in ("preview","apply") and not ctypes.windll.kernel32.GetConsoleWindow()
    p=Path("docs/LongTutor_OPSD_阶段汇报_20261221.pptx").resolve()
    assert not list(p.parent.glob("~$*阶段汇报*.pptx"))
    old=sha(p)
    assert old=="5cee8002c9f7620d2e172b653574c5c21ae8bd45adc30204aaf30f4e886309f5"
    prev=check(p)
    root=out.parent
    data=root/"routeData01/slides.json"
    slides=json.loads(data.read_text("utf8"))
    rows=slides[0]["table"]
    rows[2],rows[3]=rows[3],rows[2]
    slides[0]["title"]="已评四组中，反向 KL 的教学均分最高"
    slides[0]["second"]="起点 S 为 2.8946 分。原稿含无据描述和代答风险。公开教师 B 尚未回传。"
    slides[1]["title"]="按教师熵混合后，教学均分比正向 KL 高 0.0071"
    app=win32com.client.DispatchEx("PowerPoint.Application")
    assert app.Presentations.Count==0
    doc=None
    def render(s,tag):
        s.Export(str(out/(tag+".png")),"PNG",1280,720)
    try:
        doc=app.Presentations.Open(str(p),0,0,0)
        assert not doc.ReadOnly and doc.Slides.Count==75
        render(doc.Slides(75),"template")
        for i,content in enumerate(slides,76):
            s=doc.Slides(75).Duplicate().Item(1)
            s.MoveTo(i)
            assert s.Shapes.Count==8 and s.Shapes(8).HasTable
            for n,txt in enumerate(["附录　原专家稿续训",str(i)]+[content[k] for k in ["title","sub","footer","first","second"]],1):
                shape=s.Shapes(n)
                assert shape.HasTextFrame
                shape.TextFrame.TextRange.Text=txt
                if n in (3,4):shape.Name=("Title" if n==3 else "Subtitle")
            table=s.Shapes(8).Table
            assert table.Rows.Count==table.Columns.Count==5
            for j,row in enumerate(content["table"],1):
                for k,txt in enumerate(row,1):
                    table.Cell(j,k).Shape.TextFrame.TextRange.Text=txt
            notes=s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange
            notes.Text=content["note"]+"\r来源　LongTutor 原专家稿续训 2026-12-25，raw_opd128_20261225_r1/pairAREH01/verified.json。\rhttps://proceedings.mlr.press/v306/jin26e.html\rhttps://proceedings.mlr.press/v306/zhao26be.html"
            render(s,"draft"+str(i))
        assert old==sha(p) and doc.Slides.Count==77
        if mode=="apply":
            doc.Save()
            doc.Close()
            doc=None
            saved=check(p)
            assert all(saved.get(n)==v for n,v in prev.items())
            doc=app.Presentations.Open(str(p),-1,0,0)
            assert doc.Slides.Count==77
            for i,c in enumerate(slides,76):
                s=doc.Slides(i)
                assert s.Shapes(3).TextFrame.TextRange.Text==c["title"]
                assert s.Shapes(8).HasTable
                for j,row in enumerate(c["table"],1):
                    for k,txt in enumerate(row,1):
                        assert s.Shapes(8).Table.Cell(j,k).Shape.TextFrame.TextRange.Text==txt
                render(s,"saved"+str(i))
        info=dict(old=old,after=sha(p),slide_count=doc.Slides.Count,mode=mode,source=sha(data),tables=2)
        (out/"verified.json").write_text(json.dumps(info),"utf8")
        print(info)
    finally:
        if doc is not None:
            doc.Saved=True
            doc.Close()
        if app.Presentations.Count==0:app.Quit()
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
