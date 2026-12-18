"""Render paired intervention contrasts and fixed-prefix counts from locked tables."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
root=Path('outputs/pa_opsd/tutor_spill_20261216_r1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def run(out):
    out.mkdir()
    sources={}
    def table(folder):
        d=root/folder
        f=d/'summary.json'
        assert sha(f)==read(d/'done.json')['files'][f.name]
        sources[folder]=sha(f)
        return read(f)
    data=table('report02');paths=table('paths01')
    mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans',
        'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.edgecolor':'#9eabb4','axes.labelcolor':'#172834',
        'xtick.color':'#344854','ytick.color':'#344854','text.color':'#172834'})
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,4.65),gridspec_kw={'width_ratios':[1.27,1]})
    fig.subplots_adjust(left=.081,right=.966,top=.745,bottom=.207,wspace=.56)
    fig.text(.035,.924,'How much does a digit update depend on where it was learned?',size=14,weight='bold')
    fig.text(.035,.86,'a   Relative logit shifts on held-out edits',size=10,weight='bold')
    fig.text(.575,.86,'b   Changed digits in citations',size=10,weight='bold')
    fig.text(.575,.803,'658 bracketed digits on parent prefixes',size=8.5)
    order=[str(i) for i in range(10) if i!=7]+['others','seven']
    a.axhspan(8.55,9.45,facecolor='#eaf0f4',edgecolor='none')
    a.axhline(9.56,color='#a9b4bc',lw=.6)
    for i,(key,label,c,m) in enumerate([('positive','Block target','#b64725','o'),('move','Same draft','#15847c','s'),('cross','Other item','#34589c','^')]):
        vals=[data[key]['absolute'][k] for k in order]
        x=np.array([v['delta'] for v in vals])
        e=np.array([v['ci'] for v in vals]).T
        a.errorbar(x,np.arange(len(order))+.22*(i-1),xerr=abs(e-x),fmt=m,color=c,ms=3.6,lw=1,capsize=1.5,label=label)
    a.set_yticks(range(11),order[:-2]+['Mean','7*'])
    a.set_ylim(10.6,-.55);a.set_xlim(-.08,8.4)
    a.set_xlabel('Mean absolute change (logits)')
    a.legend(loc='lower left',bbox_to_anchor=(-.145,1.012),frameon=False,ncol=3,fontsize=8,
             columnspacing=.78,handlelength=1,handletextpad=.4,borderpad=.1)
    keys=['live','center','cal','scale']
    names=['Original','Centered','Calibrated','Scaled']
    vals=[paths[k]['bracket'] for k in keys]
    assert all(v['tokens']==658 for v in vals)
    y=np.arange(4)
    total=np.array([v['flip'] for v in vals]);seven=np.array([v['to7'] for v in vals])
    b.barh(y,total,color='#adc2d7',height=.45)
    b.barh(y,seven,color='#b64725',height=.45)
    for i,(n,k) in enumerate(zip(total,seven)):
        b.text(n+2,i,str(n),va='center',weight='bold')
        b.text(0,i+.34,str(k)+' changed to 7',color='#983713',fontsize=8,va='top')
    b.set_yticks(y,names);b.set_ylim(3.84,-.43);b.set_xlim(0,108)
    b.set_xlabel('Changed next-token predictions')
    for ax in [a,b]:
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e5eaee',lw=.7)
        ax.tick_params(length=0,pad=4)
    fig.text(.035,.066,'a  Five seeds. Bars show 95% question-cluster intervals. The mean excludes the exploratory digit 7*.',size=8)
    fig.text(.035,.027,'b  One seed. Calibration and scaling match training KL. Counts use fixed prefixes, before free generation.',size=8)
    for ext,dpi in [('pdf',300),('png',300),('preview.png',135)]:fig.savefig(out/('interventions.'+ext),dpi=dpi)
    (out/'done.json').write_text(json.dumps(dict(code=sha(Path(__file__)),sources=sources,outputs={x.name:sha(x) for x in out.iterdir()})))
if __name__=='__main__':run(root/sys.argv[1])
