"""Exclude the entire historical candidate pool before choosing the free-generation panel."""
import sys
from .source import PRE,elements,date,Path,read,rows,digest,write,add,facts
from .smoke import dataset
from .influence import questions

def panel(o):
    b=o.parent
    assert read(b/'score01/summary.json')['gate']
    train=dataset(b,'inputs01')
    prior=b.parent/'tutor_forkkl_20261217_r1/fit03_in'
    exclude=[]
    for f in ['check.jsonl','train.jsonl']:
        assert digest(prior/f)==read(prior/'manifest.json')['files'][f]
        exclude.extend(rows(prior/f))
    skip={x['i'] for r in (1,2,3) for x in read(PRE/f'fit01/result/live{r}_examples.json')}
    assert len({t['id'].split('||')[0] for t in exclude})==len(exclude)
    skip.update(x['i'] for x in exclude)
    block={k for u in exclude for k in questions(u)}
    ts=rows(PRE/'panel01/train.jsonl')
    assert len(ts)==420 and digest(PRE/'panel01/train.jsonl')==read(PRE/'panel01/manifest.json')['files']['train.jsonl']
    assert len({t['id'].split('||')[0] for t in ts})==len(ts)
    keep={}
    for t in sorted(ts,key=lambda v:v['i']):
        if t['i'] in skip or questions(t)&block or any('image_' in e for e in elements(t)) or not any(facts(t)[1:]):continue
        assert all(date(u)<date(elements(t)[0]) for u in elements(t)[1:])
        keep.setdefault(facts(t)[0],t)
    assert len(keep)==12 and all(not questions(x)&questions(y) for x in keep.values() for y in train)
    o.mkdir()
    for name,items in [('fit',train),('eval',keep.values())]:
        for t in items:add(o/(name+'.jsonl'),t)
    write(o/'manifest.json',dict(plan=digest(b/'三轮方案.md'),gate=digest(b/'score01/summary.json'),train=[t['i'] for t in train],
        eval=[t['i'] for t in keep.values()],qs=list(keep),files={f.name:digest(f) for f in o.iterdir()}))
    print(read(o/'manifest.json'))

if __name__=='__main__':panel(Path(sys.argv[1]))
