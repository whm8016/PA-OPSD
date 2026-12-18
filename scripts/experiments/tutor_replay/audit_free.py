"""Unblind once the manual judgments have been locked."""
from pathlib import Path
from collections import Counter
from ..tutor_handoff.pack import digest,load,dump,rows,write
import sys
def run(root,out):
    out.mkdir()
    v=root/'verify01'
    lab=load(root/'核算.json')
    cases=rows(v/'blind.jsonl')
    tags={int(k):m for m in ['E','U','P'] for k in lab[m]}
    assert len(tags)==sum(len(lab[m]) for m in ['E','P','U'])==len(cases)==39
    assert sorted(tags)==list(range(len(cases)))
    group=load(v/'mapping.json')
    votes=[]
    for j,g in group.items():
        for arm,k in g.items():
            x=cases[k]
            assert x['j']==int(j) and x['idx']==k
            t=tags[k]
            votes.append(dict(arm=arm,tag=t,note=lab[t][str(k)] if t!='U' else lab['rule'],**x))
    write(out/'checked.jsonl',votes)
    table={m:dict(Counter(x['tag'] for x in votes if x['arm']==m)) for m in ['base','ce','fixed','live']}
    diffs={m:sum(int(g[m]!=g['live']) for g in group.values()) for m in ['base','ce','fixed']}
    outp=dict(table=table,changed_vs_live=diffs,labels=digest(root/'核算.json'),mapping=digest(v/'mapping.json'),source=digest(v/'blind.jsonl'),code=digest(Path(__file__)))
    dump(out/'result.json',outp)
    print(table,diffs)
    print([(j,[tags[g[m]] for m in ['base','ce','fixed','live']]) for j,g in group.items()])
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2])
