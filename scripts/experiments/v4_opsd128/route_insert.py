"""Insert verified material before the next page of section 1.13. Preserve every previous node and other ZIP members."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import os,hashlib,zipfile,json,sys,uuid
from docx import Document
from docx.oxml.ns import qn
from lxml import etree as ET

def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def block_text(b):return ''.join(t.text or '' for t in b.xpath('.//w:t'))
def set_text(node,new):
    t=node.xpath('.//w:t')
    assert len(t)==1 and isinstance(new,str) and new.strip()
    t[0].text=new

def convert(source,sections):
    doc=Document(BytesIO(source));body=doc._element.body
    origin='1.13 续　新 SFT420 上的教师备课与局部纠正'
    anchor='官方格式下的诊断金标 OPSD 四题短批'
    top,=[i for i,b in enumerate(body) if block_text(b)==origin]
    stop,=[i for i,b in enumerate(body) if block_text(b)==anchor]
    assert stop>top and body[stop].xpath('./w:pPr/w:pageBreakBefore')
    assert body[top+3].tag==qn('w:tbl')
    clone={'heading':0,'lead':1,'body':2,'note':9,'label':5}
    new=[];tables=0
    for section in sections:
        assert section[0][0]=='heading' and section[0][1].startswith('1.13 续')
        assert not any(block_text(b)==section[0][1] for b in body)
        for mode,content in section:
            if mode=='table':
                tbl=deepcopy(body[top+3])
                refs=tbl.xpath('./w:tr')
                for rr in refs:tbl.remove(rr)
                assert len(content['rows'])>=2 and len(content['width'])==6 and sum(content['width'])==10166
                for col,w in zip(tbl.xpath('./w:tblGrid/w:gridCol'),content['width'],strict=True):
                    col.set(qn('w:w'),str(w))
                for i,row in enumerate(content['rows']):
                    row_style=0 if not i else (2 if i==content.get('highlight') else 3+i%2)
                    tr=deepcopy(refs[row_style])
                    for cell,x,w in zip(tr.xpath('./w:tc'),row,content['width'],strict=True):
                        width,=cell.xpath('./w:tcPr/w:tcW')
                        width.set(qn('w:w'),str(w))
                        set_text(cell,x)
                    tbl.append(tr)
                new.append(tbl);tables+=1
            else:
                elem=deepcopy(body[top+clone[mode]])
                set_text(elem,content)
                new.append(elem)
    frag=b''.join(ET.tostring(e,encoding='utf-8',with_tail=False) for e in new)
    buf=BytesIO()
    with zipfile.ZipFile(BytesIO(source)) as src,zipfile.ZipFile(buf,'w') as dst:
        for info in src.infolist():
            old=src.read(info)
            if info.filename=='word/document.xml':
                at=old.index(anchor.encode())
                pos=old.rindex(b'<w:p>',0,at)
                assert old.count(anchor.encode())==1 and b'<w:pageBreakBefore' in old[pos:at]
                merged=old[:pos]+frag+old[pos:]
                dst.writestr(info,merged)
            else:dst.writestr(info,old)
    result=buf.getvalue()
    with zipfile.ZipFile(BytesIO(result)) as newer,zipfile.ZipFile(BytesIO(source)) as old:
        assert newer.testzip() is None and newer.namelist()==old.namelist()
        for name in old.namelist():
            if name=='word/document.xml':assert newer.read(name).replace(frag,b'',1)==old.read(name)
            else:assert newer.read(name)==old.read(name)
    updated=Document(BytesIO(result));after=updated._element.body
    assert len(after)==len(body)+len(new) and len(updated.tables)==len(doc.tables)+tables
    assert all(block_text(after[i if i<stop else i+len(new)])==block_text(t) for i,t in enumerate(body))
    assert all(block_text(after[i+stop])==block_text(t) for i,t in enumerate(new))
    return result,frag,dict(original_tables=len(doc.tables),tables_added=tables,nodes_unchanged=len(body),
                     added=len(new),position=stop,old_sha=sha(source),new_sha=sha(result))

def main(out,pages,mode):
    src=read(out.parent/'routeSource01/verified.json')
    path=Path(src['source'])
    assert path.name.endswith('研究路线调研报告_V9.docx') and mode in ('check','apply')
    source=path.read_bytes()
    assert sha(source)==src['sha'].lower()
    sections=read(out.parent/pages/'pages.json')
    result,frag,info=convert(source,sections)
    info.update(path=str(path),code=sha(Path(__file__).read_bytes()),mode=mode,fragment=sha(frag))
    if mode=='apply':
        assert not list(path.parent.glob('~$*V9.docx')) and len(sections)>=2
        scratch=Path('.codex_tmp');scratch.mkdir(exist_ok=True)
        tmp=scratch/('route-'+uuid.uuid4().hex+'.tmp')
        assert tmp.resolve().drive==path.drive
        with tmp.open('xb') as f:
            f.write(result);f.flush();os.fsync(f.fileno())
        assert path.read_bytes()==source and tmp.read_bytes()==result
        os.replace(tmp,path)
        assert path.read_bytes()==result
    (out/'insert.xml').write_bytes(frag)
    (out/'verified.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),'utf8')
    print(info)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
