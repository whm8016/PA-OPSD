"""Pair the two independent audits without exposing group IDs during reading."""
import sys,numpy as np
from . import R,P,rows,dump,lines,hidden,sha
from .claims_pair import read_arm
from ..dk_teacher128.compare import pair
def create(folder):
    dev=rows(P/'dev.jsonl')
    labels={'demo':'只学示范','jointdk':'加 OPSD','optional':'删选题指令','oec':'专家接写'}
    labels.update(first='只学首错纠正',full='完整纠正后缀')
    cases=dict(read_arm(t,dev) for t in ('01','02','91','03','04','05'))
    assert set(cases)==set(labels)
    folder.mkdir()
    for k,z in cases.items():lines(folder/(k+'.jsonl'),z)
    out=['# 两人次 AI 盲读的配对结果','','每组按同一个人、同一个问题、同一类标记取交集。两次都标出才算。没有标出并不意味着正确。文字题 86 人，学情与编号 140 人。组名对读稿会话隐藏，读者可能从措辞辨认相似稿件。','','|组别|显式旧号|卡外|数学错误|其中关系错|有效提示|完整代答|正误相反|旧题说错|无据断言过程|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    tags=['explicit','external','error','relation','advance','reported','flipped','conflict','unsupported']
    cn=['显式旧号','卡外号','数学错误','其中关系错','有效提示','完整代答','正误相反','旧题说错','无据断言过程']
    def series(k,t):
        col='flags' if t in tags[:2] else 'agreed'
        return {x['index']:(x['qid'],int(bool(x[col][t]))) for x in cases[k] if t in x[col]}
    counts={}
    for k in labels:
        counts[k]={t:sum(b for a,b in series(k,t).values()) for t in tags}
        out+=['|'+labels[k]+'|'+'|'.join(map(str,counts[k].values()))+'|']
    pairs={}
    for a,b in [('optional','jointdk'),('oec','demo'),('jointdk','demo'),('first','demo'),('full','first'),('full','demo')]:
        key=a+'-'+b
        pairs[key]={}
        out+=['','## '+labels[a]+' 减 '+labels[b],'','|指标|人数|新增|消失|差值，百分点|95% 区间|','|---|---:|---:|---:|---:|---:|']
        for j,t in enumerate(tags):
            u,v=series(a,t),series(b,t)
            assert list(u)==list(v) and len(u)==(86 if 2<=j<=5 else 140) and all(u[i][0]==v[i][0] for i in u)
            x,y=[np.array([s[1] for s in d.values()],float) for d in [u,v]]
            r=pair(x,y,[m[0] for m in u.values()]);pairs[key][t]=r
            lo,hi=r['ci']
            out.append(f"|{cn[j]}|{len(x)}|{r['win']}|{r['loss']}|{100*r['mean']:+.2f}|{100*lo:+.2f} 至 {100*hi:+.2f}|")
    out+=['','区间按题号整簇抽样 20,000 次，种子 42。单种子、多个探索性比较，未校正多重检验。删选题指令组是在见到主结果后追加的检查，没有调用教学裁判。','']
    (folder/'历史与数学.md').write_text('\n'.join(out),'utf8')
    dump(folder/'verified.json',dict(counts=counts,pairs=pairs,files={p.name:sha(p) for p in folder.iterdir()}))
if __name__=='__main__':hidden();create(R/sys.argv[1])
