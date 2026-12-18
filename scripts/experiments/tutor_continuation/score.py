"""Offline evidence audit only. Keep all students. No judge requests or output edits."""
import sys,math
from pathlib import Path
from collections import Counter,defaultdict
from ..tutor_repair.task import read,rows,write,add,digest
def summary(group):
    return {k:sum(int(r[k]) for r in group) for k in ['first','joint','specific','substantive','bad','math','M','A','D','U','H','limit']}|{'n':len(group)}
def pair(left,right):
    assert set(left)==set(right)
    move=defaultdict(int)
    gains=[];losses=[]
    for i,v in left.items():
        w=right[i];assert v['q']==w['q']
        sign=int(w['joint'])-int(v['joint'])
        if sign>0:gains.append(i)
        if sign<0:losses.append(i)
        move[v['q']]+=sign
    # Under exchangeability at the problem level, flip the sign of the entire problem.
    freq=Counter({0:1})
    for d in move.values():
        if not d:continue
        new=Counter()
        for k,n in freq.items():new[k+d]+=n;new[k-d]+=n
        freq=new
    p=sum(v for k,v in freq.items() if abs(k)>=abs(sum(move.values())))/sum(freq.values())
    return dict(up=gains,down=losses,p=p,questions=len(move),changed=sum(left[i]['key']!=right[i]['key'] for i in left))
def run(o,panel):
    b=o.parent;src=b/('blind_'+panel)
    cfg=read(src/'config.json')
    assert cfg['panel']==panel and digest(src/'link.jsonl')==cfg['link'] and digest(src/'blind.jsonl')==cfg['blind']
    marks=b/(panel+'_marks.json')
    labels=read(marks);assert set(map(int,labels))==set(range(1,cfg['n']+1))
    o.mkdir();by=defaultdict(dict)
    for r in rows(src/'link.jsonl'):
        code,note=labels[str(r['j'])]
        specific='+' in code
        code=code.strip('+')
        assert note and (code=='O' or set(code)<=set('MAHDU') and code)
        j=r['first'] and code=='O'
        x=dict(r,code=code,note=note,specific=specific,joint=j,substantive=j and specific,
               bad=any(k in code for k in 'MAH'),math=not any(k in code for k in 'MU'),**{k:k in code for k in 'MAHDU'})
        add(o/'items.jsonl',x)
        a=by[r['arm']];assert r['i'] not in a
        a[r['i']]=x
    assert all(len(a)==(18 if panel=='confirm' else 62) for a in by.values())
    sm={k:summary(v.values()) for k,v in by.items()}
    comparisons={k:pair(v,by['live']) for k,v in by.items()}
    against={k:pair(by['parent'],v) for k,v in by.items()}
    gates=[]
    if panel=='confirm':
        ids=[t['i'] for t in rows(b/'screen01/confirm.jsonl')]
        for start in range(0,18,6):
            a,c=[{i:by[arm][i] for i in ids[start:start+6]} for arm in ['before','after']]
            l,r=summary(a.values()),summary(c.values())
            gates.append(dict(before=l,after=r,movement=pair(a,c),passed=r['joint']>=l['joint'] and r['bad']<=l['bad'] and r['D']<=l['D']))
    write(o/'summary.json',dict(summary=sm,to_live=comparisons,from_parent=against,gates=gates,labels=digest(marks),api=0))
    for k,v in sm.items():print(k,*[v[x] for x in ['first','joint','substantive','bad','M','A','D','U','H']],comparisons[k])
    for g in gates:print('gate',g['before']['joint'],g['after']['joint'],g['passed'])
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
