"""Freeze model snapshots, authentic token IDs and leave-one-out interventions."""
from .source import *
from .paths import common
from ..tutor_transfer.exposure import PRE as START
import shutil
def run(out,mode):
    out.mkdir()
    root=out.parent
    origin=root/'source01'
    for f,d in read(origin/'config.json')['files'].items():assert digest(origin/f)==d
    assert digest(root/'核对.txt')==read(root/'paths01/summary.json')['marks']
    students=rows(origin/'people.jsonl')
    assert len(students)==34
    for t in students:add(out/'train.jsonl',t)
    ids={t['i']:t for t in students}
    rs={(v['arm'],v['i']):v for v in rows(origin/'raw.jsonl')}
    pairs=rows(root/'paths01/pairs.jsonl')
    assert len(pairs)==20
    for r in pairs:
        i=r['i'];a=rs[r['pos'],i];b=rs[r['neg'],i]
        k=common(a['tokens'],b['tokens'])
        assert r['j']==k and r['prefix']==a['tokens'][:k] and r['win']==a['tokens'][k] and r['lose']==b['tokens'][k]
    write(out/'pairs.json',pairs)
    all_batches=[];snapshots={}
    initial=rows(PRE/'capture02/result/initial.jsonl')
    authors={t['i']:(t,v) for t,v in zip(rows(PRE/'panel01/train.jsonl'),initial,strict=True)}
    paths={'parent':START/'weights01/live3'}
    for k in range(1,4):
        stage=f'phase0{k}'
        paths[stage]=PRE/f'weights0{k+1}/live'
        cfg=read(PRE/(stage+'_in')/'manifest.json')
        assert digest(PRE/(stage+'_in')/'live.json')==cfg['files']['live.json']
        batches=read(PRE/(stage+'_in')/'live.json')
        for x in sum(batches,[]):
            i=x['i'];t=ids[i];r=rs[HIST[k-1],i]
            d,u=authors[x['donor']]
            assert t['prompt']==x['prompt'] and t['id']!=d['id'] and d['role']!='confirm'
            assert d['current']==t['current'] and d['id']==u['id'] and d['prompt']==u['prompt']
            assert x['step']==u['tokens'][x['a']:x['b']]
            z=len(x['prefix'])
            assert x['prefix']==r['tokens'][:z] and x['sentence']==truth(t,r['text'])
            x['previous']=r['tokens'][z]
        all_batches.extend(batches)
    assert len(all_batches)==6 and all(len(batch)==4 for batch in all_batches)
    write(out/'lessons.json',all_batches)
    for s,f in paths.items():
        h=digest(f/'adapter_model.safetensors')
        record=read(f.parent/(f.name+'_receipt.json'))
        assert h==record['sha']
        snapshots[s]=h
    assert snapshots['parent']==read(PRE/'phase01/result/config.json')['parent']
    assert mode in ('probe','short','drop')
    arms=[]
    if mode=='short':arms=[None,149]
    if mode=='drop':
        arms=[None]+[x['i'] for x in sum(all_batches[:2],[])]
        assert read(root/'audit_short01/passed.json')['passed']
    if mode!='probe':assert read(root/'audit_probe02/passed.json')['passed']
    config=dict(stage=out.name.removesuffix('_in'),mode=mode,arms=arms,snapshots=snapshots,
        parent=snapshots['parent'],one=read(PRE/'smoke02/result/live_receipt.json')['sha'],lr=0 if mode=='probe' else 1e-5,
        source=digest(origin/'config.json'),entry=digest(__file__),files={f.name:digest(f) for f in out.iterdir()})
    write(out/'manifest.json',config)
    print(len(ids),len(pairs),len(all_batches)*4,mode,arms)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
