from .score import *
from itertools import combinations
from collections import Counter
def run(o):
    b=o.parent;o.mkdir()
    x=rows(b/'score01/items.jsonl');d=[z for z in x if z['typ']=='dev']
    assert len(d)==120 and len(x)==152
    raw=rows(b/'audit_fit02/raw.jsonl')
    key=lambda t:(t['typ'],t['i'],t['arm'])
    assert {key(t):t['text'] for t in raw}=={key(t):t['text'] for t in x}
    dev=rows(b/'bank03/dev.jsonl')
    repeat=[t['i'] for t in dev if any(q(h)==facts(t)[0] for h in split(t)[1][H])]
    assert repeat==[46]
    prior=read(b/'diagnosis01/report.json')['prior_history_overlap']
    by={(z['arm'],z['i']):z for z in d}
    arms=('base','live','static','pool','ce')
    out={}
    for label,excluded in [('all',[]),('no_repeat',repeat),('new_history',prior),('both',repeat+prior)]:
        ids=[t['i'] for t in dev if t['i'] not in excluded]
        a={}
        for tag in arms:
            t=[by[tag,i] for i in ids]
            a[tag]=dict(ok=sum(v['ok'] for v in t),loose=sum(v['code'] in ['O','O+','A'] for v in t),use=sum(v['use'] for v in t),math=sum(v['math'] for v in t),math_only=sum(v['math'] and v['j']!=37 for v in t),uncertain=sum(v['code']=='?' for v in t))
        pairs={}
        for u,w in combinations(arms,2):
            gains=[i for i in ids if by[w,i]['ok'] and not by[u,i]['ok']]
            losses=[i for i in ids if not by[w,i]['ok'] and by[u,i]['ok']]
            assert len(gains)-len(losses)==a[w]['ok']-a[u]['ok']
            pairs[w+'-'+u]=dict(gain=gains,loss=losses,p=exact(len(gains),len(losses)))
        out[label]=dict(n=len(ids),totals=a,pairs=pairs)
        print(label,len(ids),list(v['ok'] for v in a.values()),pairs['pool-base'],pairs['pool-live'])
    assert all(out['all']['totals'][t]['ok']==v['ok'] for t,v in read(b/'score01/results.json')['dev'].items())
    write(o/'checks.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
