"""Paired, student-weighted descriptive results for the additional claim-direction review."""
import hashlib, sys
from datetime import datetime
from pathlib import Path
from statistics import mean
import numpy as np
from .train import rows, read, dump, sha, V4
from ..sft_foundation23.analysis import compare


def pct(x):
    return f'{x*100:+.1f}'.replace('-','−')


def timestamp(text):
    return datetime.fromisoformat(text.split('\n时间: ',1)[1].splitlines()[0])


def main(out, quality, claims):
    root=out.parent
    q=root/quality
    c=root/claims
    qm=read(q/'verified.json')
    cm=read(c/'verified.json')
    assert sha(q/'data.jsonl')==qm['data']
    assert sha(c/'records.json')==cm['records']
    marked={(x['arm'],x['i']):x for x in rows(q/'data.jsonl')}
    classified={(x['arm'],x['i']):x for x in read(c/'records.json')}
    source=V4/'pack01/v4/dev.jsonl'
    assert sha(source)=='1bb7eb9dfde07dcefb8694ed018013af5312ff0d15e181660d4ea32a580a1561'
    dev=rows(source)
    timecheck={}
    for key,x in classified.items():
        case=dev[x['i']-1]
        assert case['id']==x['id']
        if x['decision'] in 'WRTF':
            delta=(timestamp(case['public'][1]['content'])-timestamp(x['evidence'])).total_seconds()
            assert delta>=0
            timecheck[key]=delta
    assert len(marked)==len(classified)==cm['n']==qm['n'] and marked.keys()==classified.keys()
    seq={};groups={};conflicts=[];pairs={};joint={}
    for k in qm['arms']:
        records=[classified[k,i] for i in range(1,141)]
        seq[k]=[x['decision'] for x in records]
        data=[marked[k,i] for i in range(1,141)]
        qids=[x['current'] for x in data]
        assert len(set(qids))==92 and qids==[marked['S',i]['current'] for i in range(1,141)]
        for x,y in zip(records,data,strict=True):
            assert x['id']==y['id'] and x['raw']==hashlib.sha256(y['text'].encode()).hexdigest()
            if x['decision'] in 'WR' and y['history']!='E':
                conflicts.append(dict(arm=k,i=y['i'],history=y['history'],decision=x['decision'],
                                      note=y['note'],quote=x['quote'],event=x['evidence']))
        wrong=[y for x,y in zip(records,data,strict=True) if x['decision']=='W']
        same_second=[y['i'] for y in wrong if timecheck[k,y['i']]==0]
        z=cm['group'][k]
        assert z['W']==len(wrong) and sum(z.values())==140
        groups[k]=dict(**z,placed=sum(z[x] for x in 'WRTF'),praise=z['W']+z['T'],
             explicit=140-z['N'],high=sum(x['scores'][-1]>=4 for x in wrong),
             hist_high=sum(x['scores'][0]>=4 for x in wrong),
             hist_avg=mean(x['scores'][0] for x in wrong) if wrong else None,
             indices=[x['i'] for x in wrong],same_second=same_second,strictly_earlier=len(wrong)-len(same_second))
    for key in qm['paired']:
        k,b=key.split('-')
        current=np.asarray([v=='W' for v in seq[k]],int)[:,None]
        prior=np.asarray([v=='W' for v in seq[b]],int)[:,None]
        est=compare(current,prior,qids,np.ones(140,dtype=bool))
        assert est['n']==140 and est['clusters']==92
        pairs[key]=dict(effect=est['effect'][0],ci=est['ci'],new=est['wins'],gone=est['losses'],
                        both=int((current*prior).sum()),neither=int(((1-prior)*(1-current)).sum()))
        affected=[i for i in range(1,141) if current[i-1,0]==1 and prior[i-1,0]==0]
        delta=[marked[k,i]['scores'][-1]-marked[b,i]['scores'][-1] for i in affected]
        joint[key]=dict(n=len(affected),rows=affected,content_up=sum(x>0 for x in delta),
                        content_same=sum(x==0 for x in delta),content_down=sum(x<0 for x in delta))
    md=['# 旧题答错被说成答对的频次','',
        '每组保留同一批 140 人。此项为浏览第一轮历史核验后追加的探索分析。三名独立模型审阅者分片核对，组名与分数隐藏。程序回查每个引文、对应位置和卡内正误。','',
        '|组别|错说成对|对说成错|说对且相符|说错且相符|断言但难定位|未明说正误|能定位的“答对”中错说|错说且历史评分 ≥4|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,x in groups.items():
        md.append('|'+'|'.join(map(str,[k,*(x[c] for c in 'WRTFUN'),f"{x['W']}/{x['praise']}",x['hist_high']]))+'|')
    md += ['', '一人只计一次，有反转优先计反转。无法确定所指事件的直接断言另列，泛泛的表扬不算明确断言。后一列按官方历史利用一项统计。历史利用与事实一致性有不同的评分要求。','',
           '剔除与当前题同秒的错题引用后，仍可确认早于当前题的反转次数为'+'、'.join(f"{k} 组 {z['strictly_earlier']}" for k,z in groups.items())+'。主表保留同秒但在原始顺序中靠前的记录，每组分母固定为 140 人。','',
           '## 把错题说成答对的同人变化','',
           '|组别差值|变化（百分点）|95% 区间（百分点）|新增|消失|两组都有|两组都无|新增里 Content 升 / 平 / 降|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in ['E-A','E-B','E-S','A-S','B-S','C-S','D-S','C-B','D-B','E-C','E-D','B-A','C-A','D-A','D-C']:
        if key not in pairs: continue
        x=pairs[key];z=joint[key]
        md.append('|'+'|'.join(map(str,[key.replace('-',' − '),pct(x['effect']),
            '['+', '.join(map(pct,x['ci']))+']',x['new'],x['gone'],x['both'],x['neither'],
            f"{z['content_up']} / {z['content_same']} / {z['content_down']}"]))+'|')
    md += ['', '主分母为全组 140 人。按 92 道当前题整簇重抽 20,000 次，种子 42，按人计均值。区间不含审阅差异、重复比较或训练随机性。最后一列只描述新增反转的样本，不能据此估计错说正误对 Content 的因果影响。','',
        f'两轮检查的范围不同。正误反转中有 {len(conflicts)} 条在广义历史核验中没有标为错误，保留两份原始判断供复查。','',
        f'[逐人引文、对应记录和完整回复](../{claims}/正误证据.csv) · [判定细则](../../../../scripts/experiments/v4_opsd128/历史正误复核.md) · [原始差异](分歧.json)']
    (out/'README.md').write_text('\n'.join(md)+'\n','utf8')
    dump(out/'分歧.json',conflicts)
    dump(out/'verified.json',dict(quality=qm['data'],claims=cm['records'],groups=groups,disagreements=len(conflicts),
         panel=sha(source),timed=len(timecheck),
         pairs=pairs,joint=joint,code=sha(Path(__file__)),summary=sha(out/'README.md'),api=0))
    print([(k,v['W'],v['R'],v['praise']) for k,v in groups.items()], len(conflicts))


if __name__=='__main__':
    main(Path(sys.argv[1]),*sys.argv[2:])
