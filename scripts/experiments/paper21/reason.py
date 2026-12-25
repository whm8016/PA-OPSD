"""Descriptive drilldown. Do not interpret a judge's prose as a causal explanation."""
from . import read,rows,dump,sha,lines,hidden,R,P
from .claims_pair import read_arm
from ..dk_teacher128 import card
from pathlib import Path
from collections import Counter
import sys,re
def create(out):
    out.mkdir()
    dev=rows(P/'dev.jsonl')
    decks={}
    for t in ('01','04'):
        k,cases=read_arm(t,dev)
        grades=rows(R/f'eval{t}/{k}.jsonl')
        entries=[]
        for d,x,g in zip(dev,cases,grades,strict=True):
            assert d['id']==g['id']
            rec=g['record'];f=Path(rec['source'])
            assert sha(f)==rec['sha'] and read(f)['scores']==g['scores']
            reason=read(f)['reason']
            entries.append(dict(reply=x['answer'],scores=g['scores'],reason=reason,tag=x['agreed'],number=x['flags']['explicit'],
                                judge_mentions_number=bool(re.search(r'题号|编号|题目号|题目ID',reason,re.I))))
        decks[k]=entries
    data=[]
    for i,(x,y) in enumerate(zip(decks['demo'],decks['first'],strict=True)):
        diff=y['scores']['history_score']-x['scores']['history_score']
        data.append(dict(i=i+1,delta=diff,card=card(dev[i])['可引用历史'],demo=x,first=y))
    lines(out/'paired.jsonl',data)
    counts={}
    doc=['# 为什么数学错稿减少，历史利用的分数却下降','',
    '只看同一人从完整示范换到首错纠正后的变化。数学标签取两次 AI 盲读交集。历史利用由同一官方脚本及北邮 DeepSeek 裁判评分。下表为看过结果后的排查，分组可重叠。','',
    '|范围|人数|历史分升|持平|历史分降|历史分平均差|','|---|---:|---:|---:|---:|---:|']
    for title,keep in [('全组',lambda x,y:True),('文字题',lambda x,y:'error' in x['tag']),('含图片占位',lambda x,y:'error' not in x['tag']),('从数学错误变成可推进',lambda x,y:x['tag'].get('error') and y['tag'].get('advance')),('两份都没有显式题号',lambda x,y:not x['number'] and not y['number']),('不再无据断言步骤或错因',lambda x,y:x['tag']['unsupported'] and not y['tag']['unsupported'])]:
        delta=[x['delta'] for x in data if keep(x['demo'],x['first'])]
        n=len(delta)
        nums=[n,sum(v>0 for v in delta),delta.count(0),sum(v<0 for v in delta),sum(delta)/n]
        counts[title]=nums
        doc.append('|'+title+'|'+'|'.join(map(str,nums[:-1]))+f'|{nums[-1]:+.3f}|')
    doc+=['','## 同一个学生的两种首答','']
    for i in (140,6):
        z=data[i-1]
        doc+=['### 开发清单第 '+str(i)+' 人','']
        for label,k in [('只学示范','demo'),('首错纠正','first')]:
            a=z[k]
            doc+=[f"**{label}，历史分 {a['scores']['history_score']}**",'','> '+a['reply'].replace('\n','\n> '),'','裁判原话','',a['reason'],'']
    doc+=['第 140 人原题是“女生比男生的 2 倍多 2 人”。示范组一度把它说成只多 2 人，随后又写对了代数式。旧题只记录了答错，无法证明学生当时的思路正确。裁判认可了这个无据推断。纠正组保留了 2 倍的关系，但对旧题的描述更泛，裁判也提到语气和题号。','',
    '一条理由能说明这次评分给出了什么解释，不能说明去掉题号会因果性地扣几分。两种回答还在语气、具体程度、篇幅和教学路径上有差别。','',
    '[逐人对照及原始理由](paired.jsonl)']
    (out/'同题首答.md').write_text('\n'.join(doc),'utf8')
    dump(out/'verified.json',dict(n=len(data),counts=counts,paired=sha(out/'paired.jsonl')))
if __name__=='__main__':hidden();create(R/sys.argv[1])
