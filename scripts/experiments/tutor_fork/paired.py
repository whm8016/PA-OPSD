"""Pair each actual term with running the identical update when only that term was disabled."""
from .bank import *
from statistics import mean
def run(o):
    o.mkdir()
    z=rows(o.parent/'coverage01/rows.jsonl')
    labels=rows(B/'impact02/labeled.jsonl')
    pairs=rows(B/'impact02/pairs.jsonl')
    table=[]
    for r in z:
        if r['active']:continue
        i=r['i']
        u,=[x for x in z if x['i']==i and x['tag']=='full']
        assert u['active'] and u['hint']==r['hint'] and u['pre']==r['pre'] and r['grad']==0
        v,=[x for x in pairs if x['i']==x['omit']==i]
        for a,side in [(u,'full'),(r,'alt')]:
            q,=[x for x in labels if x['i']==i and x['name']==a['tag']]
            assert v[side]==q['key'] and a['generated']==q['text']
            assert (q['code']=='ok')==(v['before' if side=='full' else 'after']=='ok')
        record=dict(i=i,step=r['step'],pre=r['pre'],full=u['post'],omit=r['post'],effect=r['post']-u['post'],
                    full_label=v['before'],omit_label=v['after'],same=v['full']==v['alt'],
                    full_raw=u['generated'],omit_raw=r['generated'],hint=u['hint'])
        add(o/'paired.jsonl',record);table.append(record)
    assert len(table)==8
    summary=dict(active_gain=mean(x['pre']-x['full'] for x in table),omit_gain=mean(x['pre']-x['omit'] for x in table),
                 diff=mean(x['effect'] for x in table),positive=sum(x['effect']>0 for x in table),
                 changed=sum(not x['same'] for x in table),full_ok=[x['i'] for x in table if x['full_label']=='ok'],
                 omit_ok=[x['i'] for x in table if x['omit_label']=='ok'],
                 unclear=[x['i'] for x in table if 'unclear' in (x['full_label'],x['omit_label'])])
    write(o/'results.json',dict(summary=summary,hashes={n:digest(B/'impact02'/n) for n in ['pairs.jsonl','labeled.jsonl']}))
    print(summary)
if __name__=='__main__':run(Path(sys.argv[1]))
