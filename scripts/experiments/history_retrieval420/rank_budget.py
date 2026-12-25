"""Choose a display budget using train OOF only with V1 full-card cost as ceiling."""
from .rank_guard import enrich,rerank,select,evidence
from .live_gpu import rows,read,dump,sha
from .aligned_rank import SOURCE
from .cardpool import lines
import joblib,sys
from collections import Counter
from pathlib import Path

def run(out):
    root=out.parent;fit=root/'fit01'
    choice=read(fit/'decision.json')['choice']
    data=joblib.load(SOURCE/'pool01/features.joblib')[:420]
    oof=rows(fit/'oof.jsonl')
    assert sha(fit/'oof.jsonl')==read(fit/'status.json')['oof.jsonl']
    prev=rows(SOURCE/'release02/train_sft420.jsonl')
    budget=sum(len(t['positions'])+len(t['support']) for t in prev)
    cfg=dict(n=420,cap=budget,source=sha(fit/'oof.jsonl'),guard=sha(Path(__file__).with_name('rank_guard.py')),
         decision='Allow reordering when <=1% absolute OOF top1 cost; prefer stronger textual bridges; maximize total hits within original full-card budget, then fewer records',api=0)
    dump(out/'config.json',cfg)
    table=[]
    for r,t,b in zip(data,oof,prev,strict=True):
        assert r['id']==t['id']==b['id']
        anchor=evidence(r)
        ranked=enrich(r,t['rank'][choice])
        table.append(dict(id=t['id'],now=r['now'],anchor=anchor,candidates=ranked,gold=t['ref'],history={str(j):r['h'][j-1] for j in set(anchor+[x['pos'] for x in ranked])}))
    lines(out/'train.jsonl',table)
    grid=[]
    for reorder in [False,True]:
        for i in range(51):
            threshold=i/100
            m=Counter()
            for r,t in zip(data,table):
                picked=select(rerank(t['candidates']) if reorder else t['candidates'],threshold)
                g=set(t['gold'])
                ps=set(t['anchor']+[v['pos'] for v in picked])
                qs={t['history'][str(j)].split(']')[0][1:] for j in ps}
                m.update(first=bool(picked and picked[0]['q'] in g),strong=bool(picked and picked[0]['level']==2),
                     all=bool(g and g<=qs),hit=len(qs&g),shown=len(ps))
            grid.append(dict(reorder=reorder,threshold=threshold,**m))
    valid=[v for v in grid if v['shown']<=budget and v['first']>=grid[0]['first']-3]
    chosen=max(valid,key=lambda v:(v['strong'],v['hit'],-v['shown'],v['first']))
    dump(out/'grid.json',grid);dump(out/'policy.json',chosen)
    print(grid[0],grid[51],chosen)
if __name__=='__main__':run(Path(sys.argv[1]))
