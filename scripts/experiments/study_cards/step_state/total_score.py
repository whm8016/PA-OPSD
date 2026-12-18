"""Matched information sets for per-user loss: which part requires the identity of a missed item?"""
from .results import groups
from .metrics import compare
from .io import sha,read,write,rows,lines,use
from . import SEED
def run(out,source,base):
    prior=groups(base)
    for k,data in groups(source).items():
        refs={x['i']:x for x in prior[k]}
        for r in data:
            e=refs[r['i']]
            assert all(r[a]==e[a] for a in ('q','y','fold','t','u'))
            r['p'].update({j:e['p'][j] for j in ('P','O','L','Rasch','J','T','J0')})
        pairs=[tuple(x.split('-')) for x in read(use(source,'contrasts.json'))['pairs']]+[('TotPost','O'),('TotPost','P')]
        assert all(len(p)==2 and set(p)<=data[0]['p'].keys() for p in pairs)
        stats=compare(data,pairs,3000)
        sub={}
        for name,items in [('mixed',[e for e in data if e['mixed']]),('moved',[e for e in data if e['moved']]),
                       ('no_mixed',[e for e in data if not e['mixed']]),('warm',[e for e in data if e['peer']>=10])]:
            sub[name]=compare(items,pairs,3000 if name=='moved' else 0)
        write(out/(k+'_sub.json'),sub)
        write(out/(k+'.json'),stats)
        lines(out/(k+'_samples.jsonl'),[dict(i=r['i'],u=r['u'],mixed=r['mixed'],moved=r['moved']) for r in data])
        print(k,stats['n'],sub['moved']['n'],[(j,round(v,6)) for j,v in stats['loss'].items()])
        print({j:v['both'] for j,v in stats['delta'].items() if j in ('Tot-P','L-Tot','L-Rot','TotPost-Tot')})
    write(out/'checks.json',dict(source=sha(use(source,'predictions.jsonl')),base=sha(use(base,'predictions.jsonl')),
        seed=SEED,draws=3000))
