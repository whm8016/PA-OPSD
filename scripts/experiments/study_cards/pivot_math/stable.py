"""Exploratory common-support sensitivity, restricted to identical cited IDs."""
from .direction import *
def run(out):
    out.mkdir()
    source=BASE/'overall01'
    assert sha(source/'combined.jsonl')==read(source/'done.json')['hashes']['combined.jsonl']
    s=rows(source/'combined.jsonl')
    constant=[x for x in s if x['uniform']['safe'] and len({tuple(x[a]['refs']) for a in ARMS})==1]
    assert all(all(x[a]['safe'] for a in ARMS) for x in constant)
    ids={x['id'] for x in rows(BASE/'overlap01/overlap.jsonl') if x['current'] or x['text']}
    report={}
    for tag,grp in [('constant',constant),('unseen',[x for x in constant if x['id'] not in ids]),
                    ('below_cap',[x for x in s if all(not x[k]['cap'] for k in ARMS)])]:
        report[tag]=paired(grp,'pass_math')
        for x in grp:add(out/(tag+'.jsonl'),dict(id=x['id'],q=x['q'],number=x['number'],
             marks=[x[a]['mark'] for a in ARMS],refs=[x[a]['refs'] for a in ARMS]))
    print(report)
    save(out/'stats.json',report)
    save(out/'done.json',dict(source=sha(source/'done.json'),entry=sha(__file__),api=0,
             hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
