"""Round boundaries and fixed-snapshot curves. No mixing different objectives."""
import csv,sys
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from .common import *

def trace(variant,extra):
    p=V4 if variant=="V4" else A
    values=[]
    for root in [p]+[R/(tag+"_formal/result") for tag in extra]:
        series=rows(root/"rollouts.jsonl")
        for i in range(0,len(series),4):
            b=series[i:i+4]
            values.append(mean(x["loss"] for x in b))
    return values

def compact_figure(out,table,snap):
    """Separate typesetting at Word width. Reuse the exact numeric arrays behind the full-size chart."""
    fig,axes=plt.subplots(2,2,figsize=(6.38,4.62),gridspec_kw={"width_ratios":[1.6,1]})
    fig.subplots_adjust(left=.088,right=.976,bottom=.112,top=.848,hspace=.61,wspace=.27)
    train="#006b72";dev="#ba4b21";raw="#b0cfdd"
    fig.legend(handles=[Line2D([0],[0],color=raw,lw=1.3,label="各步训练"),
           Line2D([0],[0],color=train,lw=1.8,label="最近 8 步"),
           Line2D([0],[0],color=train,marker="o",markersize=4,lw=1.5,label="复算训练集"),
           Line2D([0],[0],color=dev,marker="o",markersize=4,lw=1.5,label="复算开发集")],
           loc="upper center",bbox_to_anchor=(.515,1),frameon=False,ncol=4,columnspacing=1.5,fontsize=9)
    for i,key in enumerate(["V4","A"]):
        left,right=axes[i]
        t=[r for r in table if r[0]==key]
        s=[r for r in snap if r[0]==key]
        count=len(s);width=105 if key=="V4" else 32
        for panel in (left,right):
            panel.grid(axis="y",color="#e8edf2")
            panel.tick_params(axis="both",labelsize=8.7,length=0,pad=4)
            panel.yaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
        label="V4 · 420 人" if key=="V4" else "旧 A · 128 人"
        left.set_title(label+"   每步交叉熵",loc="left",fontsize=9.6,weight="bold",color="#143951",pad=6)
        right.set_title("固定权重的交叉熵",loc="left",fontsize=9.6,weight="bold",color="#143951",pad=6)
        for j in range(1,count+1):
            part=[r for r in t if r[1]==j]
            assert len(part)==width
            if j>1:left.axvline(width*(j-1)+.5,color="#99a9b3",lw=.7,ls="--")
            left.plot([r[2] for r in part],[r[3] for r in part],color=raw,lw=.75)
            left.plot([r[2] for r in part],[r[4] for r in part],color=train,lw=1.6)
        left.set_xticks([1]+[j*width for j in range(1,count+1)])
        left.set_xlim(0,len(t)+1);left.margins(y=.085)
        right.set_xticks(range(1,count+1))
        right.margins(x=.18,y=.34)
        for col,color,dy in [(3,train,-12),(4,dev,6)]:
            right.plot([r[1] for r in s],[r[col] for r in s],"o-",color=color,lw=1.5,ms=4)
            for row in s:right.annotate(f"{row[col]:.2f}",(row[1],row[col]),xytext=(0,dy),
                               textcoords="offset points",ha="center",color=color,fontsize=8.2)
        if i==1:
            left.set_xlabel("累计更新步数",fontsize=9)
            right.set_xlabel("轮次",fontsize=9)
    fig.savefig(out/"loss_word.png",dpi=290)
    plt.close(fig)

def panel(out,branches):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"axes.spines.top":False,
         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,"figure.facecolor":"white",
         "axes.labelcolor":"#415067","xtick.color":"#566478","ytick.color":"#566478","font.size":11})
    multi=any(branches.values())
    fig,ax=plt.subplots(2,2 if multi else 1,figsize=(13,8.5) if multi else (10.7,7.4),squeeze=False,
                        gridspec_kw={"width_ratios":[1.9,1]} if multi else {})
    fig.subplots_adjust(left=.09,right=.94,bottom=.14,top=.785,hspace=.70,wspace=.23)
    fig.text(.06,.93,"SFT 训练损失与开发集表现" if multi else "SFT 第一轮训练损失",fontsize=21,color="#102e48",weight="bold")
    fig.text(.06,.885,"每步 4 人，实线为最近 8 步均值，浅色为各步原值。仅对回复正文和结束符计算交叉熵。",color="#435970")
    table=[];snap=[]
    for i,variant in enumerate(["V4","A"]):
        extra=branches[variant]
        label="teaching-v4  ·  420 人" if i==0 else "retain 后的复核示范  ·  128 人"
        v=trace(variant,extra)
        n=105 if i==0 else 32
        assert len(v)==n*(1+len(extra))
        sub=ax[i,0]
        sub.set_title(label,loc="left",pad=24 if multi else 13,color="#133448",weight="bold",fontsize=14)
        sub.grid(axis="y",color="#e8edf2")
        sub.set_ylabel("训练 CE")
        sub.set_xlabel("累计更新步数")
        for j in range(len(extra)+1):
            s=v[n*j:n*(j+1)]
            xx=[n*j+k+1 for k in range(n)]
            ma=[mean(s[max(0,k-7):k+1]) for k in range(n)]
            sub.plot(xx,s,color="#bbd6e1",lw=1.15)
            sub.plot(xx,ma,color="#017680",lw=2.25)
            if j:
                sub.axvline(n*j+.5,ls="--",color="#7b95a1",lw=.85)
            for a,b,c in zip(xx,s,ma,strict=True):
                table.append([variant,j+1,a,b,c])
            if multi:
                sub.text(n*(j+.5),1.02,f"第 {j+1} 轮",ha="center",transform=sub.get_xaxis_transform(),color="#808b99",fontsize=9)
        sub.set_xlim(.5,len(v)+1)
        sub.text(1,1.16 if multi else 1.055,f"首 8 步  {mean(v[:8]):.3f}      末 8 步  {mean(v[-8:]):.3f}",
                 transform=sub.transAxes,ha="right",color="#14546b",fontsize=10)
        if multi:
            val=ax[i,1]
            val.grid(axis="y",color="#e8edf2")
            val.set_title("同一权重下复算交叉熵",loc="left",pad=24,color="#133448",weight="bold",fontsize=14)
            items=[read(R/(tag+"/verified.json")) for tag in [("v4val01" if not i else "aval01")]+extra]
            x=range(1,len(items)+1)
            for split,lab,color in [("train","训练集","#017680"),("dev","开发集 140 人","#cb582a")]:
                y=[r[split]["loss"] for r in items]
                val.plot(x,y,"o-",color=color,lw=2,label=lab)
                for j,l in enumerate(y,1):
                    val.annotate(f"{l:.3f}",(j,l),xytext=(0,10 if split=="dev" else -16),
                        textcoords="offset points",color=color,ha="center",fontsize=10)
            val.set_xticks(list(x))
            val.set_xlabel("轮次")
            val.margins(x=.15,y=.24)
            val.legend(loc="lower left",bbox_to_anchor=(0,1.005),ncol=2,borderaxespad=0,frameon=False,fontsize=9)
            for j,r in enumerate(items,1):
                snap.append([variant,j,r["adapter"],r["train"]["loss"],r["dev"]["loss"],r["dev"]["eos"]])
    fig.text(.06,.033,"两条路线起点、学情卡与示范不同，分别判断各自趋势。开发损失使用参考正文，教学质量另看独立首答。",fontsize=10,color="#576b7d")
    fig.savefig(out/"loss.png",dpi=165)
    plt.close(fig)
    for name,header,data in [("online",["arm","epoch","step","ce","moving8"],table),("snapshot",["arm","epoch","sha","train_ce","dev_ce","dev_eos_ce"],snap)]:
        if data:
            with (out/(name+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
                w=csv.writer(f);w.writerow(header);w.writerows(data)
    if multi:compact_figure(out,table,snap)
    dump(out/"verified.json",dict(branches=branches,steps=len(table),snapshots=len(snap),png=sha(out/"loss.png"),
                                  word=sha(out/"loss_word.png") if multi else None,source=sha(Path(__file__))))
if __name__=="__main__":
    panel(Path(sys.argv[1]),{a:[t for t in sys.argv[2:] if t.startswith(a.lower())] for a in ("V4","A")})
