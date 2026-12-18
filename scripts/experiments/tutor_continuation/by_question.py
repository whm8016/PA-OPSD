"""Post hoc sensitivity. Reweight all repeated current tasks equally and display signed contributions."""
from .score import *
from ..tutor_transfer.exposure import PRE,elements,q
from fractions import Fraction
from random import Random
def run(o):
    b=o.parent
    o.mkdir()
    votes=defaultdict(lambda:defaultdict(list))
    for r in rows(b/'score_dev/items.jsonl'):votes[r['arm']][r['q']].append(int(r['joint']))
    qs=sorted(votes['live'])
    assert len(qs)==48
    data={k:{q:Fraction(sum(a[q]),len(a[q])) for q in qs} for k,a in votes.items()}
    detail={}
    for arm,arr in data.items():
        differences=[data['live'][j]-arr[j] for j in qs]
        freq=Counter({0:1})
        for d in differences:
            if not d:continue
            nxt=Counter()
            for val,n in freq.items():nxt[val-d]+=n;nxt[val+d]+=n
            freq=nxt
        p=sum(v for t,v in freq.items() if abs(t)>=abs(sum(differences)))/sum(freq.values())
        res=dict(rate=float(sum(arr.values())/len(qs)),p=p,up=sum(x>0 for x in differences),down=sum(x<0 for x in differences),
                 except3816=sum(sum(v) for j,v in votes[arm].items() if j!='3816'),n3816=sum(votes[arm]['3816']))
        detail[arm]=res
        print(arm,round(res['rate']*100,2),res['up'],res['down'],res['except3816'],res['n3816'],round(p,3))
    for j in qs:add(o/'questions.jsonl',dict(q=j,n=len(votes['live'][j]),counts={k:sum(a[j]) for k,a in votes.items()}))
    used={t['i']:t for t in rows(PRE/'panel01/train.jsonl')}
    seen=[]
    for z in [1,2,3]:
        for r in read(PRE/f'fit01/result/live{z}_examples.json'):
            for pos,x in enumerate(elements(used[r['i']])):
                if q(x)=='3816':seen.append(dict(cycle=z,i=r['i'],role='current' if not pos else 'history'))
    write(o/'rates.json',dict(results=detail,prior=seen))
    print(seen[:6])
if __name__=='__main__':run(Path(sys.argv[1]))
