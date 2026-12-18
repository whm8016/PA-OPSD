"""Offline readout from paired, unmodified model replies. Only use diagnosis after inference."""
from pathlib import Path
import sys
from ..tutor_repair.task import rows,write,digest,read,add
from ..tutor_handoff.pack import ROOT
def run(out):
    out.mkdir();v=out.parent/'verify01'
    dev=rows(v/'dev.jsonl')
    labels={x['sample_id']:x['target']['diagnosis'] for x in rows(ROOT/'gold_evidence_first/inputs_v1/dev_references.jsonl')}
    assert len(labels)==140
    names=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    mat=[[0]*5 for k in names]
    for a in dev:
        val=a['diagnosis'];key=a['id'];idx=names.index(labels[key])
        mat[idx][names.index(val) if val in names else 4]+=1
        add(out/'paired.jsonl',dict(id=key,truth=labels[key],input=val))
    n=list(map(sum,mat))
    f1=[2*mat[j][j]/max(1,n[j]+sum(r[j] for r in mat)) for j in range(4)]
    d=dict(n=n,labels=names,columns=names+['invalid'],matrix=mat,recall=[mat[j][j]/n[j] if n[j] else None for j in range(4)],
           correct=sum(mat[j][j] for j in range(4)),macro_f1=sum(f1)/4,api=0,input_only=True)
    write(out/'diagnosis.json',d);print(d)
    parts=['# 7B 一步更新前后，同一份公开输入','2026-12-16。原文按模型生成保留，截断处没有续写。前缀修正和保护段只用于训练，生成时只送入公开消息。']
    for split in ['train','dev']:
        parts+=['## '+('训练学生' if split=='train' else '开发学生')]
        for t in rows(v/(split+'.jsonl')):
            idx=t['i'];q=t['q'];a=t['public'][1]['content']
            pos='完全相同' if t['same'] else '第 %d 个词元开始不同'%(t['first']+1)
            parts+=['### 第 %s 人　题 %s　%s'%(idx,q,pos),'~~~text\n'+a.split('学情记录')[0].strip()+'\n~~~']
            if 'target' in t:parts+=['**核对依据**　'+t['why'],'**短批训练目标，可能仅覆盖经核验的部分**','~~~text\n'+t['target']+'\n~~~']
            for k,key in [('更新前','before'),('更新后','after')]:
                parts+=['**'+k+'**','~~~text\n'+t[key]+'\n~~~']
    (out/'前后原文.md').write_text('\n\n'.join(parts),'utf8')
if __name__=='__main__':run(Path(sys.argv[1]))
