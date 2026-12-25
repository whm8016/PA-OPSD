"""Validate anonymous labels, preserving a separate uncertain category."""
from .common import *
from collections import Counter
import sys,re
LEGEND=dict(R='正误相反',P='只见错答却称当时表现好',Q='旧题条件或题意冲突',X='卡片找不到相符记录',T='时间或时长无据',
    M='解法或过程无据',C='具体错因无据',K='掌握或能力无据',U='待定',D='直接报答案',W='另有数学或教学疑点',J='泛指历史')
RISKS=set('RPQXTMCK')
def blind_data():
    return [z for f in sorted((ROOT/'stream01').glob('blind*.jsonl')) for z in rows(f)]
def marks(path,blind):
    data={}
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip() or line.startswith('#'):continue
        raw,*notes=line.split('|');i,*tokens=raw.split();idx=int(i)
        x=blind[idx-1]
        assert x['i']==idx and len(tokens)==len(x['replies']),(idx,tokens,len(x['replies']))
        for p,t in zip(x['replies'],tokens):
            label=p['label'];assert label not in data
            note=' '.join(s.strip().partition(' ')[2] for s in notes if s.strip() and label[-1] in s.strip().partition(' ')[0])
            assert re.fullmatch('[HN][1-9]*[A-Z]*',t),(label,t)
            pos=list(map(int,re.findall('[1-9]',t)))
            assert len(pos)==len(set(pos)) and set(pos)<=set(p['positions']),(label,t,p['positions'])
            flags=set(t)-set('HN123456789')
            assert flags<=LEGEND.keys(),(label,flags)
            assert t.startswith('H') or not flags&(RISKS|set('UJ')) and not pos,(label,t)
            assert pos or not t.startswith('H') or flags,(label,t)
            data[label]=dict(i=idx,label=label,history=t[0]=='H',positions=pos,evidence=[x['stems'][j-1] for j in pos],
                flags=sorted(flags),risk=bool(flags&RISKS),note=note,code=t,quoted=p['content'])
    return data
def check():
    b=blind_data()
    a=marks(ROOT/'review01/marks.txt',b)
    print('complete',max(y['i'] for y in a.values()),len(a),len(b),Counter(c for r in a.values() for c in r['flags']))
if __name__=='__main__':check()
