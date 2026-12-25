"""Join independent readings by student, with error reasons. All 140 included."""
from . import read,rows,dump,lines,R,P,sha,hidden
from .report import locked,contrast
from .refs import expand
from ..dk_teacher128 import qid,header
from ..dk_teacher128.compare import pair
from collections import Counter
import numpy as np,sys

def read_arm(tag,dev):
    hist=R/('history'+tag);math=R/('math'+tag)
    name=read(hist/'key.json')['arm']
    text=rows(math/(name+'.jsonl'))
    assert sha(math/(name+'.jsonl'))==read(hist/'key.json')['source']
    hh=[locked(hist,tail) for tail in ('','02')]
    mm=[locked(math,tail) for tail in ('','02')]
    index=read(hist/'key.json')['order']
    raw=rows(hist/'blind.jsonl')
    m={v['i']:v['n'] for v in rows(math/'key.jsonl')}
    marks=rows(math/'blind.jsonl')
    assert sorted(index)==list(range(len(dev))) and len(m)==86
    histfields=('history','unsupported','conflict','flipped')
    refs=expand(dev,text)
    result=[]
    for i,(x,y,f) in enumerate(zip(dev,text,refs,strict=True)):
        n=index.index(i)+1
        assert raw[n-1]['reply']==y['text'] and y['id']==x['id']
        tags=[h[n] for h in hh]
        summary={k:all(v[k] for v in tags) for k in histfields}
        z=dict(index=i+1,qid=qid(x),input=header(x),answer=y['text'],flags=f,history=tags,agreed=summary)
        if i in m:
            j=m[i]
            assert marks[j-1]['reply']==y['text']
            z['math']=[h[j] for h in mm]
            summary.update(error=all(h[j]['main']=='E' for h in mm),advance=all(h[j]['main']=='P' for h in mm),
                           reported=all(h[j]['full'] for h in mm),relation=all(h[j]['kind']=='relation' for h in mm))
        result.append(z)
    return name,result

def compare(out):
    dev=rows(P/'dev.jsonl')
    a,b=[read_arm(tag,dev) for tag in ['01','02']]
    assert a[0]=='demo' and b[0]=='jointdk'
    out.mkdir()
    for name,data in [a,b]:lines(out/(name+'.jsonl'),data)
    stats={}
    doc=['# 两次盲读都指出了什么','',
         '盲读材料来自同一批开发学生。历史用 140 人，数学用 86 份文字题。两次分别在隐藏组名后由 AI 判断。这里按同一人同一类别的交集计数，两次没有同时认定的情况不代表正确。复读者看过匿名学情卡，可能认出措辞。','',
         '|同一学生的两次判读均标记|人数|仅学示范|加 OPSD|新出现|消失|人数差折算百分点及 95% 区间|',
         '|---|---:|---:|---:|---:|---:|---:|']
    for k,title in zip(['error','relation','advance','reported','flipped','conflict','unsupported'],
        ['数学有明确错误','其中关系错','有正确可行的提示','完整代答','明确说反旧题正误','说错旧题内容','无据断言个人步骤或错因']):
        idx=[i for i,x in enumerate(a[1]) if k in x['agreed']]
        u,v=[np.array([int(arm[1][i]['agreed'][k]) for i in idx],float) for arm in (a,b)]
        info=pair(v,u,[qid(dev[i]) for i in idx])
        info.update(demo=int(u.sum()),jointdk=int(v.sum()))
        stats[k]=info
        lo,hi=info['ci']
        doc.append(f"|{title}|{len(idx)}|{int(u.sum())}|{int(v.sum())}|{info['win']}|{info['loss']}|{100*info['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]|")
    doc+=['','区间按当前题号整簇重抽，20,000 次，种子 42。单次训练、多个指标的探索性结果，未做多重比较调整。错误可重叠。','',
      '## 只数题号会漏掉多少人','',
      '|两次均认为断言了无依据的具体步骤或错因|全部|其中未出现显式编号|','|---|---:|---:|']
    for (name,data),label in zip([a,b],['只学示范','加原版 OPSD']):
        hits=[x for x in data if x['agreed']['unsupported']]
        doc.append(f"|{label}|{len(hits)}|{sum(not x['flags']['explicit'] for x in hits)}|")
    doc+=['','[仅学示范原文与两次理由](demo.jsonl) · [加 OPSD 原文与两次理由](jointdk.jsonl)']
    (out/'两次盲读.md').write_text('\n'.join(doc)+'\n','utf8')
    dump(out/'verified.json',dict(n=140,text=86,counts=stats,files={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    hidden();compare(R/sys.argv[1])
