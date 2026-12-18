"""Measure support on natural cards, including same-prompt groups, without opening new scores."""
from .pack import *
from .ground import grounding,unpack,split,q,H
from ..time_binding.pack import PACK
from collections import defaultdict
def run(out):
    out.mkdir()
    assert verify(BASE/'ground01')['api']==0
    assert verify(TB/'full01/result')['updates']==0
    a=load(TB/'panel01/manifest.json')
    assert a['files']['train.jsonl']==sha(TB/'panel01/train.jsonl')
    teach=read(TB/'panel01/train.jsonl')
    assert len(teach)==42 and all(split(y)[1][H] and y['right'] in facts(y)[1] for x in teach for y in x['options'])
    train=read(PACK/'train.jsonl')
    assert load(PACK/'manifest.json')['train']==sha(PACK/'train.jsonl')
    dev=read(TB/'full_panel01/dev.jsonl')
    hist=read(BASE.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl')
    byid={x['id']:x for x in read(BASE/'ground01/replies.jsonl') if 'uniform' in x['sources']}
    assert len({x['id'].split('||')[0] for x in train+dev})==560
    train_empty=[x for x in train if not split(x)[1][H]]
    assert not set(x['id'] for x in teach)&set(t['id'] for t in train_empty)
    full={n:read(TB/'full01/result'/(n+'_dev.jsonl')) for n in ('fixed','mixed')}
    d=defaultdict(list)
    for i,(x,h) in enumerate(zip(dev,hist,strict=True)):
        cur,history=unpack(h)
        assert h['sample_id']==x['id']==byid[x['id']]['id'] and cur==split(x)[0]
        for name in ['uniform','fixed','mixed']:
            if name=='uniform':text=byid[x['id']]['text']
            else:
                row=full[name][i]
                assert row['id']==x['id'] and x['prompt']==row['prompt']
                text=row['content']
            g=grounding(x,history,text)
            d[name].append(dict(number=i+1,q=q(cur),**g,opening=text[:64]))
    outp={}
    for name,grp in d.items():
        outp[name]={}
        for label,rows in [('all',grp),('empty',[x for x in grp if x['empty']]),('present',[x for x in grp if not x['empty']])]:
            stats={k:sum(bool(t[k]) for t in rows) for k in ['numbers','all_good','visible','absent','any_out','adjacent']}
            stats.update(n=len(rows),q=len(set(x['q'] for x in rows)))
            outp[name][label]=stats
        print(name,outp[name]['all'],outp[name]['empty'])
        write(out/(name+'.jsonl'),grp)
    outp['training']=dict(n=len(train_empty),empty=Counter(q(split(x)[0]) for x in train_empty),
        numbered=sum(bool(mentioned(x['reference'])-{q(split(x)[0])}) for x in train_empty),
        temporal=len(teach),temporal_q=len(set(x['q'] for x in teach)))
    save(out/'results.json',outp)
    print(outp['training'])
    save(out/'done.json',dict(api=0,code=sha(Path(__file__)),source=sha(TB/'full01/result/done.json'),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
