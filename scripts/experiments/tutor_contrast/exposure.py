"""Trace earlier LoRA steps for the parent. No sealed data."""
from .plan import *
def run(o):
    o.mkdir()
    tr=rows(PRE/'panel01/train.jsonl');d={t['i']:t for t in tr}
    z=rows(o.parent/'trial02_in/targets.jsonl')
    pr=PRE.parent/'tutor_transfer_20261216_r1'
    groups={'lineage':{t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')},
      'transfer':{i for j in (1,2,3) for t in rows(pr/f'phase0{j}/result/steps.jsonl') for i in t['people']},
      'continuation':{v['i'] for j in (1,2,3) for t in rows(OLD/f'cycle0{j}/result/trace.jsonl') for v in t['rows']}}
    allids=set.union(*groups.values());fresh=[]
    for t in z:
        assert t['i'] not in allids
        assert t['prompt']==d[t['i']]['prompt'] and t['id']==d[t['i']]['id']
        facts(t);x=elements(t)[0]
        a={}
        for name,ids in groups.items():
            a[name]=[(i,n) for i in sorted(ids) for n,v in enumerate(elements(d[i])) if hits(x,exposed([v]))]
        add(o/'overlap.jsonl',dict(i=t['i'],current=facts(t)[0],hits=a))
        if not any(a.values()):fresh.append(t['i'])
    print('known updates',len(allids),'no matched task',fresh)
    write(o/'results.json',dict(groups={k:sorted(v) for k,v in groups.items()},fresh=fresh))
if __name__=='__main__':run(Path(sys.argv[1]))
