from .dispatch import *
from . import train
def build(out):
    p=V/'pack01/v4'
    people=read(train.PANEL)['fit']
    ref={r['id']:r for r in rows(p/'sft420.jsonl')}
    target={r['id']:r['target'] for r in rows(p/'tokens.jsonl')}
    data=[dict(ref[k],full=target[k],teachers={'B':ref[k]['public']}) for k in people]
    save(out/'fit.jsonl',data)
    shutil.copyfile(p/'dev.jsonl',out/'dev.jsonl')
    dump(out/'manifest.json',dict(arms='AB',fit=sha(out/'fit.jsonl'),dev=sha(out/'dev.jsonl'),base=BASE,parent=V4_SHA,source=read(p/'manifest.json'),ids=people))
    for arm in 'AB':
        fit,dev=train._inputs(out,arm,False)
        assert len(fit)==128 and not set(people)&{x['id'] for x in dev}
        assert not {r['public'][1]['content'].splitlines()[1] for r in fit}&{r['public'][1]['content'].splitlines()[1] for r in dev}
        assert max(len(r["full"]) for r in fit)<=320
    dump(out/'verified.json',dict(n=128,dev=140,ce=sum(len(r['full']) for r in data),longest=max(len(r['full']) for r in data)))
if __name__=="__main__":build(Path(sys.argv[1]))
