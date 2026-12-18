"""Bilingual, vector-first figures from the audited experiment. Coordinates in physical points."""
import json
import math
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch,Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import to_rgb
import numpy as np
from ..io import read,rows,use,write,sha
from .. import ROOT

INK='#152F40';SECOND='#405B69';BLUE='#225A80';GREEN='#007365';ORANGE='#AE481E';LIGHT='#DBE4E5'
GRAY='#6B7983';MIST='#ECF1F4';PAPER='#FFFFFF';MINT='#E4F3EE';WARM='#FEF0E7'
mpl.rcParams.update({'font.size':9,'axes.linewidth':.65,'text.color':INK,'axes.labelcolor':INK,
  'axes.edgecolor':LIGHT,'xtick.color':SECOND,'ytick.color':SECOND,'svg.fonttype':'none',
  'svg.hashsalt':'longtutor1218','pdf.fonttype':42,'pdf.compression':6,'axes.unicode_minus':False,
  'figure.facecolor':PAPER,'savefig.facecolor':PAPER,'font.family':'DejaVu Sans'})
def fnt(cn,bold):
    files=['msyh.ttc','msyhbd.ttc'] if cn else ['arial.ttf','arialbd.ttf']
    if (Path('C:/Windows/Fonts')/files[int(bold)]).is_file():
        return fm.FontProperties(fname=str(Path('C:/Windows/Fonts')/files[int(bold)]),weight='bold' if bold else 'normal')
    return fm.FontProperties(family='Noto Sans CJK SC' if cn else 'DejaVu Sans',weight='bold' if bold else 'normal')

def frame(h,cn,width=504):
    fig=plt.figure(figsize=(width/72,h/72),dpi=144)
    a=fig.add_axes((0,0,1,1),xlim=(0,width),ylim=(h,0))
    a.axis('off')
    fig.text_items=[]
    def text(x,y,label,size=9,color=INK,b=False,al='left',limit=None):
        fp=fnt(cn,b);fp.set_size(size)
        v=a.text(x,y,label,fontproperties=fp,color=color,ha=al,va='center',linespacing=1.32,clip_on=False,
                 zorder=4,parse_math=False)
        fig.text_items.append((v,limit))
        return v
    def rect(x,y,w,h,fc,edge='none',r=0):
        box=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,
                           edgecolor=edge,lw=.65,zorder=0)
        a.add_patch(box)
    def ln(x,y,x2,y2,c=LIGHT,lw=.7,style='solid'):
        a.plot([x,x2],[y,y2],c=c,lw=lw,solid_capstyle='butt',ls=style,zorder=1)
    def arrow(x,y,x2,y2,c=GRAY,rad=0.):
        a.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=9,color=c,
            lw=.95,shrinkB=.5,shrinkA=.5,connectionstyle=f'arc3,rad={rad}'))
    return fig,a,text,rect,ln,arrow

def save(fig,out,name,cn):
    from PIL import ImageOps
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    w,h=fig.canvas.get_width_height()
    labels=[];clashes=[]
    for v,limit in fig.text_items:
        if not v.get_visible():continue
        z=v.get_window_extent(renderer=renderer)
        t=v.get_text()
        if z.x0<-.01 or z.x1>w+.01 or z.y0<-.01 or z.y1>h+.01:clashes.append(('edge',t))
        if limit is not None and z.width>limit*2+.03:clashes.append(('width',t,round(z.width/2,1),limit))
        for box,old in labels:
            if z.overlaps(box):clashes.append(('overlap',t,old))
        labels.append((z,t))
    assert not clashes,(name,cn,clashes[:8])
    stem=name+('_zh' if cn else '_en')
    for fmt in ['svg','pdf','png']:
        dest=out/(stem+'.'+fmt)
        meta={'Date':None} if fmt=='svg' else {'CreationDate':None,'ModDate':None} if fmt=='pdf' else {}
        fig.savefig(dest,dpi=320,format=fmt,metadata=meta,pad_inches=0)
        if fmt=='svg':
            import re
            s=dest.read_text('utf8')
            family="'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif" if cn else "Arial, 'Liberation Sans', sans-serif"
            s=re.sub(r'font-family:[^;"]+',lambda m:'font-family: '+family,s)
            # Matplotlib versions with CSS font shorthand may use the default name.
            s=s.replace("'DejaVu Sans'",family)
            dest.write_text(s,encoding='utf8',newline='\n')
    fig.savefig(out/(stem+'-preview.png'),dpi=144)
    plt.close(fig)
    return dict(name=stem,labels=len(labels),overlap=0)

def example(out,cn):
    e=next(x for x in rows(use('joint01','samples.jsonl')) if x['i']==85087)
    pair=e['math']
    assert pair['witness']==[85083,85084] and pair['action']=='320' and pair['possible']=='310'
    assert abs(e['actual']-pair['switched_p'])<1e-13
    ev={x['i']:x for x in rows(use('replica01','events.jsonl'))}
    assert [ev[k]['q'] for k in pair['witness']]==['1066','417']
    assert all(ev[k]['t']==ev[85083]['t']<ev[e['i']]['t'] for k in pair['witness'])
    fig,a,T,R,L,A=frame(188,cn)
    M=lambda zh,en:zh if cn else en
    T(4,10,M('对同一名学生，预测相同，该引用的事实却变了','Same forecast, different evidence for the same learner'),12,INK,True)
    T(4,28,M('3 月 13 日的两条历史同刻入库。只交换正误。3 月 17 日预测笔记本分配题。','Two exercises share a March 13 timestamp. Only their outcomes change. A March 17 notebook problem follows.'),8.7,SECOND,False,limit=496)
    for col,start in enumerate((4,258)):
        R(start,42,242,74,MIST if not col else WARM,r=4)
        title=[M('A　真实记录','A   Observed log'),M('B　同总分的构造对照','B   Feasible alternative')][col]
        T(start+10,54,title,9.7,BLUE if not col else ORANGE,True)
        for j,label in enumerate((M('分草莓','Strawberries'),M('分桃子','Peaches'))):
            y=76+21*j
            sign=(col==1-j)
            T(start+10,y,label,9,INK,True)
            T(start+83,y,['2x + 12 = 5x − 6','14x + 10 = 16x + 2'][j],8.9,INK,limit=98)
            T(start+230,y,M('答对' if sign else '答错','Correct' if sign else 'Wrong'),9,GREEN if sign else ORANGE,True,'right')
        A(start+121,116,start+121,124,BLUE)
    R(4,125,496,24,INK,r=3)
    v=e['actual']
    T(252,137,M(f'两题答对一道　｜　预测器的全部输入相同　｜　笔记本题预测正确率均为 {v:.4%}',f'1 of 2 correct     •     Identical forecaster inputs     •     Predicted success on notebooks  {v:.4%}'),9.5,PAPER,True,'center',482)
    for col,start in enumerate((4,258)):
        A(start+121,150,start+121,157)
        R(start,158,242,27,WARM if col==0 else MINT,r=3)
        T(start+121,171,[M('草莓题答错，可用来核对错因','Revisit the strawberry error'),M('草莓题答对，可作成功例题','Cite the prior strawberry success')][col],9.6,ORANGE if col==0 else GREEN,True,'center',235)
    return save(fig,out,'01-evidence',cn)

def predict(out,cn):
    M=lambda zh,en:zh if cn else en
    fig,a,T,R,L,A=frame(189,cn)
    study=['train','stage','dev']
    labels=[M('训练','Train'),M('二阶段','Stage'),M('开发','Dev')]
    z=[read(use('budget_score01' if i==0 else 'budget_ext_score01',k+'.json')) for i,k in enumerate(study)]
    ranges=[read(use('env_score01' if i==0 else 'env_ext_score01',k+'.json')) for i,k in enumerate(study)]
    T(3,10,M('A   逐题正误还能改善多少预测？','A   Added value of item outcomes'),11,INK,True)
    T(3,26,M('总分模型减去逐题模型的对数损失，乘 1,000','Log loss of totals minus item model, × 1,000'),8.6,SECOND,limit=245)
    T(269,10,M('B   同一总分下，预测能变多少？','B   How much can forecasts move?'),11,INK,True)
    T(269,26,M('开发集 14,232 次初答的概率区间宽度','Forecast range across 14,232 dev attempts'),8.6,SECOND,limit=232)
    tx=lambda v:52+53.5*(v+1)
    for tick in [-1,0,1,2]:
        x=tx(tick);L(x,37,x,135,GRAY if tick==0 else LIGHT,1.0 if tick==0 else .65,'dashed' if tick==0 else 'solid')
        T(x,144,str(tick).replace('-','−'),8,SECOND,False,'center')
    L(51,135,tx(2.58),135)
    L(256,3,256,183)
    for i,e in enumerate(z):
        d=e['delta']['L-Tot']
        lo,hi=-np.array(d['both'][::-1])*1000
        point= -d['point']*1000
        assert lo<0<hi<2.57
        yy=52+33*i
        T(3,yy,labels[i],9,INK,True)
        L(tx(lo),yy,tx(hi),yy,BLUE,1.5)
        for bound in (lo,hi):L(tx(bound),yy-3,tx(bound),yy+3,BLUE,1.1)
        a.plot(tx(point),yy,'o',ms=6,mec='white',mew=.7,mfc=BLUE,zorder=3)
        T(tx(point),yy-9,'+'+format(point,'.2f'),8.25,BLUE,True,'center')
    T(3,165,M('三组的双向聚类 95% 区间都包含零。','All three two-way 95% intervals include zero.'),8.6,BLUE,True,limit=245)
    T(3,180,M('点为按学生等权的差。正值偏向逐题模型。','Equal learner weight. Positive favors items.'),8.55,SECOND,limit=245)
    # CDF over all allocation widths, not across random draws from fictitious responses.
    width=np.sort(np.array([x['hi']-x['lo'] for x in rows(use('env_ext01','predictions.jsonl')) if x['u']>560])*100)
    assert len(width)==ranges[2]['n']==14232
    assert abs(np.quantile(width,.95)-ranges[2]['uncertainty']['pct'][5]*100)<1.e-8
    X=lambda v:299+32.9*v
    Y=lambda v:135-v*94
    for tick in (0,.25,.5,.75,1.):
        L(X(0),Y(tick),X(6),Y(tick))
        T(X(0)-6,Y(tick),format(tick,'.0%'),7.95,SECOND,False,'right')
    for u in range(7):
        T(X(u),144,str(u),8,SECOND,False,'center')
    pos=np.linspace(0,6,1201);p=np.searchsorted(width,pos+1e-11,'right')/len(width)
    a.fill_between(X(pos),Y(p),Y(0),fc=MINT,alpha=.85,zorder=.8)
    a.step(X(pos),Y(p),c=GREEN,lw=1.65,where='post',zorder=2)
    for j,frac in enumerate((.5,.95)):
        v=np.quantile(width,frac)
        L(X(v),Y(frac),X(v),Y(0),GREEN,.75,'dotted')
        a.plot(X(v),Y(frac),'o',ms=5.6,mec='white',mew=.6,mfc=GREEN,zorder=3)
        T(X(v)+7,Y(frac)+[1,12][j],f'P{frac*100:.0f}   {v:.2f}',8.5,GREEN,True)
    T(269,165,M('横轴为最高与最低预测正确率之差（百分点）。','Width in percentage points. Vertical axis is CDF.'),8.55,GREEN,True,limit=232)
    T(269,180,M(f'纵轴为累积比例。最大值 {max(width):.2f}，长尾未画全。',f'Maximum {max(width):.2f}. Plot ends at 6 points.'),8.5,SECOND,limit=232)
    return save(fig,out,'02-forecasts',cn)

def retrieval(out,cn):
    M=lambda zh,en:zh if cn else en
    fig,a,T,R,L,A=frame(207,cn)
    src=read(use('recheck01','all.json'))
    ext=read(use('replication01','primary.json'))
    T(3,10,M('选出两条能同时用对的历史证据','Finding two usable precedents'),11.8,INK,True)
    T(3,27,M('每例固定选两题。色条表示两题一对一错且规则程序三项全判对，橙点表示误引异类题。','Bars show correct use of one success and one error. Dots show use of an unrelated item.'),8.7,SECOND,limit=497)
    y0=67
    labels=[M('原相似度','Similarity'),M('优先一对一错','Opposite signs'),M('再核对题干','Text rule'),M('题干与标签都核对','Text and tags')]
    for r in range(4):
        y=y0+r*22
        if r==3:R(1,y-10,502,20,MINT,r=2)
        T(3,y,labels[r],8.8,GREEN if r==3 else INK,r==3,limit=86)
    for j,x in enumerate([src,ext]):
        n=x['n'];col=97+j*211
        title=M('公开留出','Held-out panel') if j==0 else M('另取训练历史','Other training logs')
        T(col,45,title+f'   n = {n}',9.45,INK,True)
        T(col+180,45,M('例数','Cases'),8.2,SECOND,False,'center')
        fun=lambda pct:col+pct*431
        for tick in (0,.1,.2,.3):
            v=fun(tick)
            L(v,56,v,144,LIGHT,.7)
            T(v,154,format(tick,'.0%'),8,SECOND,False,'center')
        for r,k in enumerate((['rule.by.original','rule.by.variety','rule.by.rule','rule.by.rule.tags'],
                             ['original','variety','rule','dual'])[j]):
            y=y0+r*22
            a=x['counts'][k]
            c=GREEN if r==3 else BLUE
            R(col,y-5,fun(a['used']/n)-col,10,c,r=1)
            v=fun(a['wrong']/n)
            R(v-3.1,y-3.1,6.2,6.2,ORANGE,PAPER,r=3.05)
            T(col+175,y,str(a['used']),9,c,True,'right')
            T(col+180,y,'/',8,GRAY,False,'center')
            T(col+185,y,str(a['wrong']),9,ORANGE,True,'left')
        delta=x['comparisons' if not j else 'paired']['used']['rule.by.rule.tags-rule.by.variety' if not j else 'dual-variety']
        lo,hi=100*np.array(delta['two_way'])
        m=100*delta['point']
        T(col,176,f'{m:+.2f}   [{lo:+.2f}, {hi:+.2f}]'.replace('-','−'),9.45,GREEN,True)
    T(3,176,M('末行减第二行','Last vs. second'),8.5,INK,True)
    L(1,187,502,187)
    T(3,199,M('差值按全部样本计算，单位为百分点。括号中是按学生和题簇双向重抽的 95% 区间。','Differences use all cases, in percentage points. Intervals resample learners and target clusters (95%).'),8.4,SECOND,limit=497)
    return save(fig,out,'03-retrieval',cn)

def training(out,cn):
    M=lambda zh,en:zh if cn else en
    V=[read(use('verify_'+str(s)+'_01','verified.json')) for s in [42,314,2026]]
    F=[[read(use(kind+str(s)+'_01','verified.json')) for s in [42,314,2026]] for kind in ['echeck_','lcheck_']]
    assert all(z['passed'] and set(z['arms'])==set(['ce','live','off','pure']) for z in V)
    assert [len(x['arms']) for v in F for x in v]==[6,6,6,3,3,3]
    fig,a,T,R,L,A=frame(244,cn)
    def box(x,y,w,h,c,heading,sub,k=INK):
        R(x,y,w,h,c,r=3)
        T(x+w/2,y+12,heading,9.35,k,True,'center',w-7)
        T(x+w/2,y+27,sub,8.15,SECOND,False,'center',w-7)
    T(4,10,M('A   在学生自己的前缀上学习','A   Distillation on sampled student prefixes'),11.25,INK,True)
    T(498,10,M('一代，每组每个种子 72 步','72 steps per arm and seed'),8.5,SECOND,False,'right')
    box(4,26,134,38,MIST,M('可见历史','Public input'),M('三题题文和两条旧题正误','3 problems + 2 outcomes'),BLUE)
    box(164,26,168,38,MINT,M('学生模型逐位采样','Student samples decisions'),M('空 → 关系 → 关系加首条引用','Empty, relation, relation + citation'),GREEN)
    box(358,26,142,38,WARM,M('额外训练材料','Training context'),M('结构标注、列式、同类关系','Labels, equations and links'),ORANGE)
    A(138,45,164,45,BLUE)
    box(358,90,142,39,WARM,M('固定同源教师','Frozen base teacher'),M('相同前缀，输出三个概率','Same prefix, 3 probabilities'),ORANGE)
    A(429,65,429,90,ORANGE)
    L(295,64,295,76,GREEN,.9);L(295,76,373,76,GREEN,.9);A(373,75.5,373,90,GREEN)
    box(164,90,168,39,MINT,M('只更新学生 LoRA','Only student LoRA updates'),M('弱标 CE 与前向 KL 各半','½ weak CE + ½ forward KL'),GREEN)
    A(358,109,332,109,ORANGE);A(199,64,199,90,GREEN)
    box(4,90,134,39,MIST,M('弱标监督','Weak supervision'),M('题型与可用旧题事实','Relations and logged facts'),BLUE)
    A(138,109,164,109,BLUE)
    L(4,141,500,141)
    T(4,154,M('B   只把经复核的经验交给教师','B   One round of error-driven revision'),11.25,INK,True)
    T(498,154,M('同一父代，九组各 24 步','Same parent, 9 arms × 24 steps each'),8.5,SECOND,False,'right')
    for j,(h,b) in enumerate([(M('发现','Discover'),M('53 例，按人统计错误','53 cases, rank errors')),
                               (M('复核','Validate'),M('26 例，比较等长提醒','26 cases, length control')),
                               (M('教师纠错','Revise teacher input'),M('只提醒异类误引','Unrelated items only')),
                               (M('撤去提醒复测','Test student alone'),M('208 例，两种顺序','208 cases, both orders'))]):
        xx=4+129*j
        box(xx,169,109,38,[MIST,MIST,WARM,MINT][j],h,b,[BLUE,BLUE,ORANGE,GREEN][j])
        if j<3:A(xx+109,188,xx+129,188,GRAY)
    T(4,226,M('部署时撤掉结构标注和提醒。模型只回答新题的关系，以及两道旧题各自能否引用、当时对错。','At test time, the student sees only the three texts and two outcomes. No teacher or reminder is available.'),8.8,SECOND,limit=496)
    return save(fig,out,'04-distillation',cn)
