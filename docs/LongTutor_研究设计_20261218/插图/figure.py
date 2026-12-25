"""Rebuild the two original vector figures from text. No network, no experimental calls.
Run with Python, ReportLab and pypdfium2 from Windows with Microsoft YaHei fonts.
"""
from pathlib import Path
from html import escape
from math import atan2,sin,cos
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2
DIR=Path(__file__).resolve().parent
for n,f in [('Text','msyh.ttc'),('Heavy','msyhbd.ttc')]:
    pdfmetrics.registerFont(TTFont(n,'C:/Windows/Fonts/'+f,subfontIndex=0))
INK='#132D41'; TEXT='#324A5C'; MUTE='#5D7383'; LINE='#566F80'; WHITE='#FFFFFF'
GREEN='#146857'; G='#EAF5F0'; G2='#80B8A6'
BLUE='#20548C'; B='#EBF2FA'; B2='#86A9CC'
GOLD='#895018'; A='#FFF4DF'; A2='#D5A158'
GRID='#CAD6DF'; WASH='#F4F7F9'
def begin(filename,w,h):
    global c,W,H,svg,path
    W,H=w,h
    path=DIR/filename
    c=canvas.Canvas(str(path.with_suffix('.pdf')),pagesize=(w,h),invariant=1)
    c.setTitle(filename)
    c.setAuthor('LongTutor')
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(filename)}">',
        '<style>text {font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;}</style>']
    rect(0,0,w,h,WHITE,WHITE,0,0)
def start(name):
    svg.append('<g id="'+name+'">')
def end():
    svg.append('</g>')
def rect(x,y,w,h,fill,stroke,rad=8,sw=1.4):
    c.setStrokeColor(HexColor(stroke));c.setFillColor(HexColor(fill));c.setLineWidth(sw)
    c.roundRect(x,H-y-h,w,h,rad,fill=1,stroke=int(sw>0))
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def label(x,y,s,size=15,color=TEXT,bold=False,align="middle",limit=None):
    font='Heavy' if bold else 'Text'
    w=pdfmetrics.stringWidth(s,font,size)
    if limit is not None and w>limit+.5:
        raise ValueError((s,w,limit))
    c.setFillColor(HexColor(color));c.setFont(font,size)
    {'middle':c.drawCentredString,'start':c.drawString,'end':c.drawRightString}[align](x,H-y,s)
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{align}">{escape(s)}</text>')
def pathline(pts,col=LINE,sw=1.8,arr=True,dash=False):
    c.setStrokeColor(HexColor(col));c.setLineWidth(sw);c.setLineCap(1);c.setLineJoin(1)
    if dash:c.setDash([6,5])
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    c.drawPath(p)
    c.setDash()
    ex=' stroke-dasharray="6 5"' if dash else ''
    svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in pts)+f'" stroke="{col}" stroke-width="{sw}" fill="none" stroke-linejoin="round" stroke-linecap="round"{ex}/>')
    if not arr:return
    x,y=pts[-1];a,b=pts[-2];ang=atan2(y-b,x-a);v=8
    q=[(x,y)]+[(x-v*cos(ang+z),y-v*sin(ang+z)) for z in (-.47,.47)]
    obj=c.beginPath();obj.moveTo(x,H-y)
    for x,y in q[1:]:obj.lineTo(x,H-y)
    obj.close();c.setFillColor(HexColor(col));c.drawPath(obj,fill=1,stroke=0)
    svg.append('<polygon points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in q)+f'" fill="{col}"/>')
def down(x,a,b,co=LINE):
    pathline([(x,a),(x,b)],co)
def box(x,y,w,h,top,body='',kind=0,sz=17,small=14):
    fill,stroke,ink=[(WASH,GRID,INK),(G,G2,GREEN),(A,A2,GOLD),(B,B2,BLUE),(INK,INK,WHITE)][kind]
    rect(x,y,w,h,fill,stroke)
    lines=body.split('\n') if body else []
    top_y=y+(h+sz*.73-len(lines)*(small+6))/2
    label(x+w/2,top_y,top,sz,ink,True,limit=w-13)
    for i,s in enumerate(lines):
        label(x+w/2,top_y+(i+1)*(small+6),s,small,WHITE if kind==4 else TEXT,limit=w-12)
def done():
    svg.append('</svg>')
    path.with_suffix('.svg').write_text('\n'.join(svg),encoding='utf8')
    c.showPage();c.save()
    pdf=pypdfium2.PdfDocument(str(path.with_suffix('.pdf')))
    page=pdf[0]
    for z,ext in ((3.4,'.png'),(1.12,'_view.png')):
        img=page.render(scale=z).to_pil()
        img.save(str(path)+ext)
    pdf.close()

def main():
    begin('01_研究框架',720,695)
    start('public-input')
    box(6,6,460,54,'学习者的历史作答','题目、时间、正误及知识点',0,18,14.5)
    box(496,6,218,54,'当前错题','题面、任务与时间',0,18,14.5)
    down(116,61,96);down(360,61,96)
    pathline([(450,61),(450,78),(561,78),(561,96)])
    down(645,61,96)
    box(6,97,220,84,'时序学习行为','练习次数和实际间隔\n最近一次成功与失败',1,17.5,15)
    box(250,97,220,84,'掌握状态与不确定性','在同类操作上的成败\n证据条数与缺失',1,17.5,15)
    box(494,97,220,84,'数学知识成分','识别量、关系和所求\n核对原文与方程',1,17.5,15)
    pathline([(493,139),(471,139)],GREEN,1.65)
    down(116,182,214);pathline([(360,182),(360,197),(273,197),(273,214)])
    down(604,182,214)
    box(6,215,340,64,'可部署的学生状态','保留事实、支持量和来源题号',1,18,15)
    box(374,215,340,64,'新旧题的数学关系','哪些步骤可以复用，哪些必须改',1,18,15)
    down(176,280,304,GREEN)
    down(544,280,304,GOLD)
    box(6,305,340,60,'公开输入 x','当前题、学生状态和可引用的旧题',1,18,15)
    box(374,305,340,60,'备课资料 z','题间分析、训练专用标注与专家经验',2,18,15)
    end()
    start('teacher-only')
    down(176,366,394,GREEN)
    pathline([(263,366),(263,379),(457,379),(457,394)],GREEN)
    down(544,366,394,GOLD)
    box(6,395,340,75,'学生模型自主生成教学稿','只读公开输入，逐词采样\n同一前缀送给教师',3,18,14.5)
    box(374,395,340,75,'学情分析与教学规划','结合公开输入与备课资料\n确定证据、诊断假设与下一步',2,18,14.5)
    down(544,471,506,GOLD)
    pathline([(275,471),(275,536),(373,536)],BLUE)
    label(323,527,'原前缀',14,BLUE,True)
    box(374,507,340,61,'固定同源教师','同一前缀预测下一词，梯度截断',2,18,15)
    down(125,471,594,BLUE)
    label(136,536,'学生分布',14,BLUE,True,'start')
    down(544,569,594,GOLD)
    box(6,595,708,49,'在策略自蒸馏　匹配教师分布，结合标注监督，只更新学生模型',kind=3,sz=17)
    down(360,645,658,BLUE)
    box(6,659,708,32,'部署时只保留更新后的导师与公开输入　　撤去备课材料和经验库',kind=4,sz=15.5)
    end()
    done()
def loop():
    begin('02_经验如何更新',720,291)
    start('fast-checks')
    box(7,7,209,75,'上一轮的真实错稿','定位错误句和原前缀\n附可核对的历史依据',0,17,14)
    box(255,7,210,75,'复核适用条件','查数学依据和反例\n排除无据的学生归因',2,17,14)
    box(504,7,209,75,'候选经验','只给教师备课使用\n保留冻结经验作对照',2,17,14)
    pathline([(217,44),(254,44)]);pathline([(466,44),(503,44)])
    down(609,83,125,GOLD)
    box(504,126,209,74,'同起点在线蒸馏','两组只改经验内容\n相同更新步数和预算',3,17,14)
    box(255,126,210,74,'撤去经验再测','新题、新学生与旧能力\n核查得失能否复现',3,17,14)
    box(7,126,209,74,'保留或回滚','有稳定净增才继承\n失败则保留上一代',1,17,14)
    pathline([(503,163),(466,163)]);pathline([(254,163),(217,163)])
    pathline([(111,125),(111,84)],GREEN,1.8,True,True)
    label(129,109,'下一轮',14,GREEN,True,'start')
    end()
    start('negative')
    rect(7,221,706,62,WASH,GRID,5,1)
    label(23,246,'只在读到经验时改善',15.5,INK,True,'start')
    label(230,246,'记录为检索的即时作用，不能归为参数保留。',15,TEXT,False,'start')
    label(23,270,'当前学生模型没有更新',15.5,INK,True,'start')
    label(230,270,'只记录教师提示的变化，不计作自进化训练。',15,TEXT,False,'start')
    end()
    done()
if __name__=="__main__":
    main()
    loop()
