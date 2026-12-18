"""Use exactly the same revision examples, order, base and optimization as the six original arms."""
from .io import sha,write,read,use,rows,lines
from . import DIR,ROOT
from .evolve import PLANS
PLAN='局部纠错补充约定.md'
def run(out,second,audit,*checks):
    import shutil
    a=read(use(second,'checks.json'))
    confirmed=read(use(audit,'verified.json'))
    assert a['key']==a['note']=='other' and a['screen']==confirmed['check']
    assert confirmed['plan']==sha(ROOT/PLAN)
    assert a['plans']==[sha(ROOT/k) for k in PLANS]
    baseline={str(read(use(k,'verified.json'))['seed']):k for k in checks}
    assert sorted(int(k) for k in baseline)==sorted(a['seeds']) and len(checks)==3
    assert all(read(use(k,'verified.json'))['panel']==sha(use(second,'samples.jsonl')) for k in checks)
    a['baseline']=baseline
    a.update(arms={'slotblank':(.5,'live'),'slotnote':(.5,'live'),'hard':(.5,'live')},
            guide={'slotblank':'blank','slotnote':'note'},extra=sha(ROOT/PLAN),panel=second,audit=audit)
    for f in ['samples.jsonl','discover.jsonl']+[f'seed{r}.jsonl' for r in a['seeds']]:
        shutil.copyfile(use(second,f),out/f)
        assert sha(use(second,f))==sha(out/f)
    write(out/'checks.json',a)
    print(a['panel'],a['people'],a['n'],a['positions'],a['arms'])
