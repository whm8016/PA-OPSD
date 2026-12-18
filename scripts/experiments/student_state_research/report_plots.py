"""Publication figures, traceable aggregates and physical-width offline checks."""
from common import *
from xml.sax.saxutils import escape
import subprocess
from xml.etree import ElementTree as ET
WIDTH=1140
INK='#172936';TEXT='#324e5a';MUTE='#536975';GRAY='#d3dde0'
STAGE='#007365';DEV='#995115'
proof=Path(os.environ.get('LONGTUTOR_PROOF_SVG','proof_svg.py')).expanduser()
class Drawing:
    def __init__(self,title,height,desc):
        self.seq=[f'<svg xmlns="http://www.w3.org/2000/svg" width="165mm" height="{165*height/WIDTH:.2f}mm" viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
          f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
          '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>',
          f'<rect width="{WIDTH}" height="{height}" fill="#fff"/>']
        self.plots=[]
    def add(self,s):self.seq.append(s)
    def group(self,name):self.add(f'<g id="{name}">')
    def end(self):self.add('</g>')
    def text(self,x,y,s,size=21,color=INK,bold=400,align='start'):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{bold}" fill="{color}">{escape(str(s))}</text>')
    def line(self,x,y,x1,y1,col=GRAY,w=1.5,dash=''):
        st=f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<line x1="{x:.3f}" y1="{y}" x2="{x1:.3f}" y2="{y1}" stroke="{col}" stroke-width="{w}"{st}/>')
    def point(self,x,y,s):
        if s=='dev':
            self.add(f'<rect x="{x-7:.2f}" y="{y-7}" width="14" height="14" fill="#fff" stroke="{DEV}" stroke-width="3"/>')
        else:self.add(f'<circle cx="{x:.2f}" cy="{y}" r="8" fill="{STAGE}" stroke="white" stroke-width="1.2"/>')
    def interval(self,x,y,lo,hi,sp):
        col=STAGE if sp=='stage' else DEV
        self.line(lo,y,hi,y,col,3)
        for z in [lo,hi]:self.line(z,y-6,z,y+6,col,2.5)
        self.point(x,y,sp)
    def legend(self,y):
        self.point(42,y-7,'stage');self.text(61,y,'二阶段 · 14,952 次',21,STAGE,600)
        self.point(328,y-7,'dev');self.text(347,y,'开发 · 14,232 次',21,DEV,600)
    def save(self,out,name):
        a='\n'.join(self.seq+['</svg>'])
        ET.fromstring(a)
        (out/(name+'.svg')).write_text(a,encoding='utf8')
        (out/'gray'/(name+'_gray.svg')).write_text(a.replace(STAGE,'#222222').replace(DEV,'#646464').replace(INK,'#111111').replace(TEXT,'#444444').replace(MUTE,'#525252').replace(GRAY,'#cccccc'),encoding='utf8')
def pretty(x,d=3):
    return ('{0:.'+str(d)+'f}').format(x).replace('-','−')
def equip():
    return ['stage','dev']
def forest(out,get):
    names=[('完整知识路径','ms_score01','path-path_opp'),('旧主操作','ms_score01','op-op_opp'),
           ('旧所求分组','ms_score01','goal-goal_opp'),('新主操作','structure_score02','operation-exposure'),
           ('新条件及所求','structure_score02','same_condition_role-exposure'),('新数学特征合用','structure_score02','joint-exposure'),
           ('近题与远题成绩差','contrast_score01','semantic-semantic_opp')]
    title='控制练习机会后，局部成绩增量的区间均包含零'
    a=Drawing(title,860,'以历史初答为目标，两个公开组各自与同机会基线配对。负数表示损失下降。')
    a.group('heading')
    a.text(24,47,title,34,INK,700)
    a.text(25,89,'每人先求平均，再对人平均　·　对数损失差 × 1,000　·　负值表示加入局部成绩后改善',22,TEXT)
    a.legend(138);a.text(1114,138,'点估计   [ 95% 区间 ]',21,TEXT,600,'end')
    a.end()
    x=lambda val:270+(val+.45)/.9*526
    a.group('zero-axis')
    for v in (-.4,-.2,0,.2,.4):
        a.line(x(v),182,x(v),754,GRAY if v else MUTE,1.5 if v else 2,'5 5' if v else '')
        a.text(x(v),177,pretty(v,1) if v else '0',20,MUTE,500,'middle')
    a.end()
    for i,(label,root,key) in enumerate(names):
        y=194+80*i
        a.group('measure-'+str(i+1));a.line(24,y-3,1116,y-3,GRAY,1)
        a.text(28,y+43,label,23,INK,600)
        for j,sp in enumerate(equip()):
            record=get(root,'A_'+sp+'_ci' if root=='ms_score01' else sp+'_all')
            v=(record if root=='ms_score01' else record['ci'])['loss'][key]
            p,lo,hi=[z*1000 for z in [v['point'],*v['both']]]
            assert -.45<lo<=p<=hi<.45 and lo<=0<=hi
            yy=y+19+32*j
            a.interval(x(p),yy,x(lo),x(hi),sp)
            a.text(1115,yy+7,f'{pretty(p)}   [ {pretty(lo)},  {pretty(hi)} ]',20,DEV if j else STAGE,550,'end')
        a.end()
    a.line(24,754,1116,754,TEXT,1.3)
    a.text(24,794,'每行比较增加本人局部成绩前后，两组保留相同的题面和练习机会。各行基线不同。',21,TEXT)
    a.text(24,831,'区间按人和题簇同时重采样 5,000 次。跨零表示当前结果无法把改善与抽样波动区分开。',21,TEXT)
    a.save(out,'local')

def parts(out,get):
    rows=[get('part_final02',sp+'_all') for sp in equip()]
    title='个人批次成绩主要帮助估计这一批会错几道'
    a=Drawing(title,630,'左图估计已答批次内错题数量的损失下降，右图估计给定错题数后位置损失下降。两图刻度不同。')
    a.group('heading')
    a.text(24,48,title,35,INK,700)
    a.text(25,90,'题难和练习机会 → 加入历史批次成绩　·　每题损失下降 × 1,000　·　正值表示改善',22,TEXT)
    a.legend(138)
    a.text(1116,138,'按人配对 95% 区间',21,TEXT,600,'end');a.end()
    for j,(label,desc,key,scale) in enumerate([('A　估计错题数','每批会错几道','count',90.),('B　定位错题','给定错题数，具体错在哪几题','location',1.)]):
        x0=26+566*j
        a.group('panel-'+key)
        a.text(x0,195,label,27,INK,700);a.text(x0,230,desc,21,TEXT)
        x=lambda v:x0+19+v/scale*476
        for tick in ([0,30,60,90] if not j else [0,.25,.5,.75,1]):
            a.line(x(tick),255,x(tick),405,GRAY if tick else TEXT,1.5,'5 5' if tick else '')
            a.text(x(tick),435,f'{tick:g}',20,TEXT,500,'middle')
        for m,data in enumerate(rows):
            g=data['contrasts']['total-opportunity'][key]
            v,lo,hi=[-k*1000 for k in (g['estimate'],*g['student_interval'][::-1])]
            assert 0<=lo<=v<=hi<=scale
            yy=266+83*m
            a.text(x0+35,yy+2,f'{v:.3f}   [ {lo:.3f},  {hi:.3f} ]',22,DEV if m else STAGE,600)
            a.interval(x(v),yy+33,x(lo),x(hi),equip()[m])
        a.line(x0+19,405,x0+495,405,MUTE)
        a.end()
    a.line(569,166,569,444,GRAY)
    a.group('context')
    a.line(24,464,1116,464,INK)
    share=[]
    for r in rows:
        d=r['contrasts']['total-opportunity']
        share.append(d['count']['estimate']/d['total']['estimate']*100)
    a.text(24,509,f'错题数部分占总改善的 {share[0]:.1f}%（二阶段）和 {share[1]:.1f}%（开发）。两幅图的横轴刻度不同。',24,INK,650)
    a.text(24,556,'损失只在评分后分成两部分。实际批次错题数没有进入预测输入。单题、全对或全错批次',21,TEXT)
    a.text(24,593,'的位置损失为零。区间由固定预测按学生配对重采样 5,000 次得到。',21,TEXT)
    a.end();a.save(out,'parts')
def availability(out,get):
    q=get('contrast_score01','dev_all')['coverage'];m=get('handoff03','summary')['all']
    title='匹配越具体，可用来区分个人表现的历史越少'
    a=Drawing(title,832,'左侧列出开发组历史初答的可对照批次，下面列出当前错题中可核对的异簇初答。')
    a.group('heading')
    a.text(24,47,title,34,INK,700)
    a.text(24,99,'①   开发组的 14,232 次初答',26,INK,700)
    a.text(24,138,'同一历史批次里，必须同时有可比较的相关题和参照题。',22,TEXT)
    a.end()
    for j,(intro,desc,base,fields) in enumerate([
         ('有历史对照','成绩有差异',14232,[('题干相似度','semantic'),('完整路径','path'),('主操作','operation'),('条件及所求','direction')]),
         ('能找到历史','既有对又有错',700,[('完整路径','full_path'),('主操作','operation'),('同条件及所求','same_condition_role'),('再要求跨情境','strict_transfer')])]):
        y0=182+j*328
        a.group('coverage-'+str(j))
        if j:
            a.text(24,y0-81,'②   700 个已答错的当前题',26,INK,700)
            a.text(24,y0-42,'只取更早、不同题簇的本人初答。两栏均按当前样本数统计。',22,TEXT)
        a.text(24,y0,'匹配依据',20,TEXT,600)
        a.text(238,y0,'0',20,TEXT,400,'middle');a.text(727,y0,f'{base:,}',20,TEXT,400,'end')
        a.text(903,y0,intro,21,INK,600,'end');a.text(1114,y0,desc,21,STAGE,600,'end')
        a.line(24,y0+13,1115,y0+13)
        for idx,(label,key) in enumerate(fields):
            if j==0:full=q[key+'_ct']['n'];mixed=q[key+'_differs']['n']
            else:full=m[key];mixed=m[key+'_mixed']
            assert mixed<=full<=base
            y=y0+45+48*idx
            a.text(25,y+7,label,22,INK,500)
            for high,length,col,w in [(y-7,full,INK,7),(y+7,mixed,STAGE,9)]:
                a.line(238,high,727,high,'#e7ecee',1.6)
                if length:a.line(238,high,238+489*length/base,high,col,w)
            a.text(903,y+8,f'{full:,}',24,INK,600,'end')
            a.text(1114,y+8,f'{mixed:,}',24,STAGE,700,'end')
        a.end()
    a.line(24,733,1115,733,INK)
    a.text(24,770,'上图比较两侧平均正确率。下图统计有正反证据的样本，跨情境还要求同操作、同条件、同所求。',20,TEXT)
    a.text(24,804,'下图唯一严格跨情境样本曾做过当前题。限定当前题簇首次出现后，此类样本为 0。',20,TEXT)
    a.save(out,'coverage')

def run(out):
    if not proof.is_file():raise FileNotFoundError('Set LONGTUTOR_PROOF_SVG to the path of the optional proof_svg.py helper')
    files=[];inputs={}
    def get(name,key):
        path=source(name)/(key+'.json')
        checkfile(path,read(path.parent/'status.json')['files'][path.name]['sha256'])
        files.append(path);v=read(path);inputs[name+'/'+key]=v;return v
    (out/'gray').mkdir()
    forest(out,get);parts(out,get);availability(out,get)
    sign(out,sorted(set(files)))
    save(out/'specification.json',dict(proof=sha(proof),width_mm=165,source=list(inputs),figures=['parts','local','coverage']))
    svgs=sorted(out.glob('*.svg'))+sorted((out/'gray').glob('*.svg'))
    cmd=[sys.executable,'-B','-X','utf8',str(proof),*[str(p) for p in svgs],'--mm','165','--out',str(out/'proof')]
    result=subprocess.run(cmd,encoding='utf8',capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (out/'proof.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
    print(result.stdout[-1200:]);assert result.returncode==0,result.stderr[-1200:]
    checks=json.loads(result.stdout)
    assert len(checks)==6 and not any(v['errors'] for v in checks.values())
    save(out/'verified.json',dict(vectors=checks,images={p.name:sha(p) for p in (out/'proof').glob('*.png')}))
