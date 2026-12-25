"""Offline checks only. Pair all blind records by learner and bootstrap by question."""
from . import R,P,rows,read,dump,hidden,sha
from .report import math_marks,LABEL
from ..dk_teacher128 import qid
from ..dk_teacher128.compare import pair
from collections import Counter
import numpy as np,sys
def create(out):
    out.mkdir()
    dev=rows(P/'dev.jsonl')
    pos={}
    for d in R.glob('math[0-9][0-9]'):
        if (d/'lock.json').exists():pos.update(math_marks(d,dev))
    doc=['# 教学首答的本地配对复核','','按学生逐条配对，86 人文字题。54 人题目有图片占位，不作数学对错判断。盲读者为同一 AI 会话，可能记得读过的措辞。主对照和专家接写的第二次判读另列。差值是前组减后组，错误和代答越少越好，有效提示越多越好。','',
         '|比较|观察项|前组|后组|新增|消失|差值，百分点|按题重抽 95% 区间|','|---|---|---:|---:|---:|---:|---:|---:|']
    pairs={}
    for a,b in [('sdpo','b1'),('critic','rewrite_control'),('critic','sdpo'),('scope','uniform'),('first','demo'),('full','first'),('oec','demo'),('jointdk','demo'),('optional','jointdk')]:
        if not {a,b}<=pos.keys():continue
        key=a+'-'+b
        pairs[key]={}
        idx=sorted(pos[a])
        assert idx==sorted(pos[b]) and len(idx)==86
        for label,get in [('数学错',lambda x:x['main']=='E'),('有效提示',lambda x:x['main']=='P'),('完整代答',lambda x:x['full'])]:
            x,y=[np.asarray([get(pos[j][i]) for i in idx],float) for j in (a,b)]
            z=pair(x,y,[qid(dev[i]) for i in idx]);pairs[key][label]=z
            lo,hi=z['ci']
            doc.append(f"|{LABEL[a]} 减 {LABEL[b]}|{label}|{int(x.sum())}|{int(y.sum())}|{z['win']}|{z['loss']}|{100*z['mean']:+.1f}|{lo*100:+.1f} 至 {hi*100:+.1f}|")
    doc+=['','按当前题聚类抽样 20,000 次，种子 42。仅用于探索。各组曲线在首个更新后可以分开，不能把效果全部归因到某条具体反馈。','']
    (out/'本地配对.md').write_text('\n'.join(doc),'utf8')
    calls=R/'content/calls'
    ledger={}
    for p in sorted(R.glob('eval[0-9][0-9]/verified.json')):
        v=read(p)
        for k,w in v['results'].items():
            assert w['sha']==sha(p.parent/(k+'.jsonl'))
            claims=list(calls.glob(k+'_*.claim'))
            slots={j.stem.split('.')[0] for j in claims}
            errors=Counter(read(j)['status'] for j in calls.glob(k+'_*.error'))
            usage=sum(read(j)['usage']['total_tokens'] for j in calls.glob(k+'_*.json'))
            ledger[k]=dict(first=len(slots),retry=len(claims)-len(slots),total=len(claims),errors=dict(errors),
                tokens=usage,n=w['n'],reused=w['reused'],valid=w['valid'])
    assert sum(t['total'] for t in ledger.values())==len(list(calls.glob('*.claim')))==767
    assert sum(t['tokens'] for t in ledger.values())==783948
    dump(out/'verified.json',dict(n=140,text=86,arms=list(pos),pairs=pairs,ledger=ledger,source=sha(out/'本地配对.md')))
if __name__=='__main__':hidden();create(R/sys.argv[1])
