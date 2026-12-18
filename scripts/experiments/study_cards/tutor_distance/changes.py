"""New features use only dated public attempts before the target."""
from ..harness.features import fields
import re
import numpy as np

PAT=re.compile(r'扩大|缩小|余数|平均|相同|同时|增加|减少|差|和|倍|比|至少|至多|最大|最小|面积|周长|相遇|追及|速度|时间|正好|恰好|剩|共|几种|多少种|每|一共|如果|假如|后来|比例|[+\-×÷=]')

def form(s):
    body=s.partition('知识点:')[0].split('\n',1)[1]
    kind=body[:2]
    body=re.sub(r'image_\S+','图',body)
    body=re.sub(r'\d+(?:\.\d+)?','#',body)
    body=body.replace(r'\times','×').replace(r'\div','÷')
    body=re.sub(r'[\s$，。；：、]','',body)
    return kind,set(PAT.findall(body)),set(zip(body,body[1:]))

def frac(a,b):
    return len(a&b)/max(1,len(a))

def changes(cur,history):
    c=fields(cur)
    kind,rel,grams=form(cur)
    tags=set(c['concepts'])
    v={'正确':[],'错误':[]}
    for j,s in enumerate(history,1):
        h=fields(s)
        if h['result'] not in v or not h['date'] or h['date']>=c['date'] or h['qid']==c['qid']:continue
        shared=tags&set(h['concepts'])
        if not shared:continue
        k,r,g=form(s)
        signal=[frac(tags,shared),frac(rel,r),frac(grams,g),int(kind==k),
                frac(tags,shared)*frac(rel,r),frac(tags,shared)*frac(grams,g),
                float(tags<=shared and rel<=r and kind==k),float(rel<=r and bool(rel))]
        v[h['result']].append((j,signal,r))
    values=[];positions={}
    for outcome,items in v.items():
        positions[outcome]=[x[0] for x in items]
        z=np.array([x[1] for x in items],float).reshape(-1,8)
        high=z.max(axis=0,initial=0.)
        joint=set().union(*(x[2] for x in items))
        coverage=frac(rel,joint)
        values.extend([*high,coverage,coverage-high[1],min(1,len(items)/5)])
    return [len(rel),*values],positions
