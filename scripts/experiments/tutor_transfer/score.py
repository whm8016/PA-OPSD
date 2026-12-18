"""Offline paired audit, not an official Content score."""
from .blind import *
import math
from collections import defaultdict

def contrast(data,a,b):
    shared=[k for k in data if a in data[k] and b in data[k]]
    assert len(shared)==len(data)
    x=[(data[k][a],data[k][b]) for k in shared]
    d=defaultdict(int)
    for u,v in x:
        assert u['q']==v['q']
        d[u['q']]+=int(u['joint'])-int(v['joint'])
    null=Counter({0:1})
    for z in d.values():
        nxt=Counter()
        for s,w in null.items():
            nxt[s+z]+=w
            nxt[s-z]+=w
        null=nxt
    total=sum(d.values())
    p=sum(v for k,v in null.items() if abs(k)>=abs(total))/(2**len(d))
    def changes(m):return dict(win=[u['i'] for u,v in x if u[m] and not v[m]],loss=[u['i'] for u,v in x if not u[m] and v[m]])
    return dict(delta=total,n=len(x),questions=len(d),qdelta=d,p=p,joint=changes('joint'),math=changes('math'),clean=changes('clean'))

def run(dest,stage,marks):
    dest.mkdir()
    folder=dest.parent/stage
    cards=rows(folder/'review.jsonl')
    links=read(folder/'links.json')
    labels={}
    for row in (dest.parent/marks).read_text('utf8').splitlines():
        if not row.strip():continue
        num,code,note=row.split(' ',2)
        j=int(num)
        assert j==cards[j-1]['j'] and j>0 and note and code
        key=cards[j-1]['key']
        assert key not in labels and (code=='O' or set(code)<=set('MADUH'))
        labels[key]=(code,note,j)
    assert len(cards)==len(labels)
    assert len(links)==len(ARMS)*157
    result={}
    for bucket in ('all','confirm','unread','transfer','old','extra'):
        by=defaultdict(dict)
        arms={}
        for arm in ARMS:
            data=[t for t in links if bucket in t['sets'] and t['arm']==arm]
            arms[arm]=dict(n=len(data),first=sum(v['first'] for v in data),limit=sum(v['limit'] for v in data))
            if bucket=='all':continue
            for t in data:
                code,note,j=labels[t['key']]
                v=dict(**t,j=j,code=code,note=note,joint=code=='O' and t['first'],
                       math=not set('MU')&set(code),clean=not set('AH')&set(code),
                       **{s:s in code for s in 'MADUH'})
                assert arm not in by[v['i']]
                by[v['i']][arm]=v
                if bucket in ['confirm','transfer']:add(dest/'per_item.jsonl',v)
            for field in ['joint','math','clean',*'MADUH']:
                arms[arm][field]=sum(t[arm][field] for t in by.values())
        pairs={}
        if bucket!='all':
            for other in ARMS:
                if other!='live':pairs[other]=contrast(by,'live',other)
        result[bucket]=dict(arms=arms,live_vs=pairs)
        print(bucket,[(a,v.get('joint'),v.get('math'),v['first']) for a,v in arms.items()])
    write(dest/'summary.json',result)
    write(dest/'config.json',dict(labels=digest(dest.parent/marks),links=digest(folder/'links.json'),review=digest(folder/'review.jsonl'),entry=digest(__file__)))
if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
