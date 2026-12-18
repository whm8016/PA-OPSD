"""Post hoc citation check on the visible history only, all denominators included."""
from pathlib import Path
from collections import Counter
import sys
from ..tutor_handoff.pack import G,load,dump,rows,digest,write
from ..tutor_repair.task import status,q,split,REF,H
from ..tutor_replay.joint_eval import paired

def run(gen,out):
    out.mkdir()
    panel=rows(G.parent/'panel01/inputs/dev.jsonl')
    allrows=[];groups={};summary={};pairs={}
    for arm,h in load(gen/'done.json').items():
        f=gen/f'{arm}.jsonl'
        assert h==digest(f)
        items=groups[arm]=[]
        for j,(z,c) in enumerate(zip(rows(f),panel,strict=True),1):
            assert z['id']==c['id'] and z['prediction']==c['prediction']
            cur,card,_=split(c)
            s=status(c,z['content'])
            visible={q(t) for t in card[H]}
            outside=[k for k in s['refs'] if k not in visible]
            assert s['outside']==bool(outside)
            row=dict(j=j,q=q(cur),arm=arm,external=outside,atleast3=any(len(k)>=3 for k in outside),
                     first_out=bool(s['first'] and s['first'] not in visible),**s)
            items.append(row);allrows.append(row)
        summary[arm]={k:sum(x[k] for x in items) for k in ['outside','first_out','atleast3','conflict','eligible','hit','wrong','silent','safe']}
        summary[arm]['frequent']=Counter(i for x in items for i in x['external']).most_common(8)
        print(arm,summary[arm])
    for a in groups:
        for b in ['base','fixed']:
            if a==b:continue
            left,right=groups[a],groups[b]
            assert len(left)==len(right)==140
            pairs[a+'-'+b]={k:paired([x['q'] for x in left],[int(x[k])-int(y[k]) for x,y in zip(left,right,strict=True)])
                    for k in ['outside','first_out','atleast3','safe','hit','silent']}
    write(out/'records.jsonl',allrows)
    dump(out/'metrics.json',dict(source=digest(gen/'done.json'),entry=digest(Path(__file__)),groups=summary,pairs=pairs))
if __name__=='__main__':
    p=Path(sys.argv[1]);run(p/sys.argv[3]/'generated',p/sys.argv[2])
