"""Typesetting for the LongTutor research memo, adapted from the local 80-paper report."""
from pathlib import Path
from datetime import datetime,timezone
import os,shutil,json
from zipfile import ZipFile
from lxml import etree as E
from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.text.run import Run
from .summarize import PROJECT,STEM
from .. import ROOT
BASE=Path.cwd()
D=PROJECT
links={}
INK="102B40"; BODY="142B3B"; GR="007365"; LINK="154F7D"; MUTED="465F71"
for k,v in links.items():
 if isinstance(v,Path):
    assert v.exists() or k=="report",(k,v)
    links[k]=v.as_uri()
doc=Document()
s=doc.sections[0]
s.page_width=Inches(8.5);s.page_height=Inches(11)
s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
s.header_distance=Inches(.49);s.footer_distance=Inches(.49)
cp=doc.core_properties
cp.title='LongTutor　个人历史如何用于辅导'
cp.subject='数学知识成分、学生状态、在策略自蒸馏与教学技能自进化'
cp.author='LongTutor 研究项目';cp.last_modified_by='LongTutor 研究项目'
cp.keywords='LongTutor, PA-OPSD, 教育数据挖掘, 学生建模'
cp.comments=''
cp.created=cp.modified=datetime(2026,12,18,0,0,tzinfo=timezone.utc)
def color(x):return RGBColor.from_string(x)
def setfont(r,cn='宋体',size=12,b=False,col=BODY,en='Times New Roman'):
 r.font.name=en;r.font.size=Pt(size);r.font.bold=b;r.font.color.rgb=color(col)
 x=r._element.get_or_add_rPr()
 f=x.find(qn("w:rFonts"))
 for k in list(f.attrib):
    if 'theme' in k.lower():del f.attrib[k]
 for k in ('ascii','hAnsi','cs'):f.set(qn("w:"+k),en)
 f.set(qn("w:eastAsia"),cn)
def preset(n,cn,pt,b,col,spacing,after,before):
 st=doc.styles[n] if n in doc.styles else doc.styles.add_style(n,WD_STYLE_TYPE.PARAGRAPH)
 if n!="Normal":st.base_style=doc.styles["Normal"]
 setfont(st,cn,pt,b,col)
 pf=st.paragraph_format;pf.line_spacing=Pt(spacing);pf.space_after=Pt(after);pf.space_before=Pt(before)
 pf.keep_with_next=n in ('Title','Heading 1','Heading 2')
 pf.keep_together=False;pf.widow_control=True
 ppr=st.element.get_or_add_pPr()
 for border in ppr.findall(qn("w:pBdr")):ppr.remove(border)
 for x in ppr.findall(qn('w:snapToGrid')):ppr.remove(x)
 node=O('w:snapToGrid');node.set(qn('w:val'),'0');ppr.append(node)
 if n in ('Title','Heading 1','Heading 2'):
    for el in st.element.xpath('./w:rPr/w:spacing'):st.element.find(qn("w:rPr")).remove(el)
preset("Normal",'宋体',12,False,BODY,19.2,7,0)
preset("Title",'微软雅黑',19,True,"101C26",31,9,0)
preset("Heading 1",'微软雅黑',16.5,True,"101C26",27,9,0)
preset("Heading 2",'微软雅黑',12.5,True,INK,21,4,7)
preset("正文注释",'宋体',10,False,MUTED,15.1,5,2)
preset("横表",'宋体',10.5,False,BODY,15.7,0,0)
preset("图题",'宋体',10,False,MUTED,15.3,6,4)
preset("文档信息",'微软雅黑',9.25,False,MUTED,15,0,0)
for nm in ("Header","Footer"):preset(nm,'微软雅黑',9.2,False,MUTED,15,0,0)
def field(p,name,default):
 r=p.add_run()
 b=O("w:fldChar");b.set(qn("w:fldCharType"),"begin")
 i=O('w:instrText');i.set(qn("xml:space"),"preserve");i.text=' '+name+' '
 a=O('w:fldChar');a.set(qn("w:fldCharType"),"separate")
 t=O('w:t');t.text=str(default)
 e=O('w:fldChar');e.set(qn('w:fldCharType'),'end')
 for n in (b,i,a,t,e):r._r.append(n)
def bar(p):
 p.style='文档信息';p.paragraph_format.tab_stops.add_tab_stop(Inches(6.49),WD_TAB_ALIGNMENT.RIGHT)
p=s.header.paragraphs[0];bar(p)
setfont(p.add_run('LongTutor    /    个人历史与错题辅导'),'微软雅黑',9.5,True,GR)
p.add_run('\t实验复盘    /    2026.12')
p=s.footer.paragraphs[0];bar(p);p.add_run('仅使用公开划分　　2026 年 12 月 18 日\t');field(p,'PAGE',1);p.add_run(' / ');field(p,'NUMPAGES',6)
# Keep an editable Word version and an equivalent text index.
import re
md=[];refs=[]
def runs(p,t,sz=12,cn='宋体',b=False,c=BODY):
 for tok in re.split(r'(\{\{[^{}]+\}\}|\*\*[^*]+\*\*)',t):
    if not tok:continue
    if tok.startswith('{{'):
        k,label=tok[2:-2].split('|')
        url=links[k];refs.append([label,url])
        h=O('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
        el=O('w:r');h.append(el);p._p.append(h)
        r=Run(el,p);r.text=label;setfont(r,cn,sz,b,LINK);r.underline=True
    elif tok.startswith('**'):
        setfont(p.add_run(tok[2:-2]),'微软雅黑',sz-.4,True,INK)
    else:
        setfont(p.add_run(tok),cn,sz,b,c)
def textmd(s):
 def convert(m):
    k=m[1];url=links[k]
    if url.startswith('file:'):
        from urllib.parse import unquote
        url=os.path.relpath(unquote(url[8:]),PROJECT.resolve()).replace('\\','/')
    return '['+m[2]+']('+url+')'
 return re.sub(r'\{\{([^|]+)\|([^}]+)\}\}',convert,s)
def h(s,first=False):
 p=doc.add_paragraph(s,style='Title' if first else 'Heading 1')
 if not first:p.paragraph_format.page_break_before=True
 md.append(('# ' if first else '## ')+s)
def sub(s):
 p=doc.add_paragraph(s,style='Heading 2')
 md.append('### '+s)
def para(t,kind="Normal",lead=None):
 p=doc.add_paragraph(style=kind);normal=kind=="Normal";size=12 if normal else 10
 runs(p,t,size,'宋体',False,BODY if normal else MUTED)
 if lead:p.paragraph_format.line_spacing=Pt(lead)
 md.append(textmd(t))
 return p
def note(t):return para(t,'正文注释')
def pic(f,cap,w=6.46):
 p=doc.add_paragraph();p.alignment=1
 fmt=p.paragraph_format;fmt.space_before=Pt(1);fmt.space_after=Pt(0);fmt.line_spacing=1.;fmt.keep_with_next=True
 image=p.add_run().add_picture(str(PROJECT/'插图'/(f+'.png')),width=Inches(w))
 image._inline.docPr.set("descr",cap)
 md.append('!['+cap+'](插图/'+f+'.svg)')
 caption=para(cap,'图题')
 caption.paragraph_format.keep_together=True
def tab(values,widths,right=(),size=10.5,pad=72):
 assert sum(widths)==100
 table=doc.add_table(rows=len(values),cols=len(widths))
 table.autofit=False;table.alignment=WD_TABLE_ALIGNMENT.CENTER
 props=table._tbl.tblPr;w=props.find(qn('w:tblW'));w.set(qn('w:w'),'9360');w.set(qn('w:type'),'dxa')
 edges=O('w:tblBorders')
 for tag in ('top','bottom','left','right','insideH','insideV'):
    el=O('w:'+tag);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4')
    el.set(qn('w:color'),'D6E0E6' if tag!='insideV' else 'DBE4EA');edges.append(el)
 props.append(edges)
 box=O('w:tblCellMar')
 for k,v in [('left',108),('right',108),('top',pad),('bottom',pad)]:
    r=O('w:'+k);r.set(qn('w:type'),'dxa');r.set(qn('w:w'),str(v));box.append(r)
 props.append(box)
 for j,v in enumerate(widths):table.columns[j].width=Inches(6.5*v/100)
 for i,row in enumerate(values):
    assert len(row)==len(widths)
    tr=table.rows[i];pr=tr._tr.get_or_add_trPr();pr.append(O('w:cantSplit'))
    if i==0:pr.append(O('w:tblHeader'))
    for j,t in enumerate(row):
        x=table.cell(i,j);x.width=Inches(6.5*widths[j]/100)
        x.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER if len(t)<24 else WD_CELL_VERTICAL_ALIGNMENT.TOP
        sh=O('w:shd');sh.set(qn("w:fill"),'DFEDEB' if i==0 else 'F5F8FA' if i%2==0 else 'FFFFFF')
        x._tc.get_or_add_tcPr().append(sh)
        p=x.paragraphs[0];p.style="横表"
        p.paragraph_format.keep_with_next=(i==0)
        p.paragraph_format.line_spacing=Pt(15.7 if size>=10.5 else 15.1)
        p.alignment=WD_ALIGN_PARAGRAPH.RIGHT if j in right else WD_ALIGN_PARAGRAPH.LEFT
        runs(p,t,size if i else min(10.5,size),'微软雅黑' if i==0 else '宋体',i==0,INK if i==0 else BODY)
 md.append('\n'.join('| '+' | '.join(textmd(t).replace('\n','<br>') for t in row)+' |'+('\n| '+' | '.join('---:' if j in right else '---' for j in range(len(widths)))+' |' if not i else '') for i,row in enumerate(values)))
def equation(text,parts):
 p=doc.add_paragraph()
 p.alignment=1;p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(6)
 p.paragraph_format.line_spacing=1.07
 equation=O('m:oMath')
 def fill(n,seq):
    if isinstance(seq,str):seq=[seq]
    for it in seq:
        if isinstance(it,str):
            r=O("m:r");pr=O('m:rPr');prop=O('m:sty');prop.set(qn('m:val'),'p');pr.append(prop)
            r.append(pr);t=O("m:t");t.set(qn('xml:space'),'preserve');t.text=it;r.append(t);n.append(r)
        elif it[0]=='f':
            fraction=O('m:f');num=O('m:num');den=O('m:den');fill(num,it[1]);fill(den,it[2])
            fraction.append(num);fraction.append(den);n.append(fraction)
        elif it[0]=='s':
            elem=O('m:sSub');e=O('m:e');s=O('m:sub');fill(e,it[1]);fill(s,it[2]);elem.append(e);elem.append(s);n.append(elem)
 fill(equation,parts);p._p.append(equation)
 md.append(text)
def finish():
 doc.save(str(D/(STEM+'.docx')))
 (D/(STEM+'.md')).write_text('\n\n'.join(md)+'\n',encoding='utf8')
 (D/'正文链接.json').write_text(json.dumps(refs,ensure_ascii=False,indent=1),encoding='utf8')
 print(len(doc.paragraphs),'paragraphs',len(doc.tables),'tables',len(doc.inline_shapes),'figures',len(refs),'links')
