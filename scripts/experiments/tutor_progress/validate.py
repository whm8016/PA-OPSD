"""Crosscheck assigned cohorts, literal edits and recovered weights against archived predictions."""
from pathlib import Path
import sys,math,json
import numpy as np
import joblib
from collections import Counter,defaultdict
from ..tutor_repair.task import read,rows,write,add,digest
from .estimate import adapt
def run(root,out):
    out.mkdir()
    fit=root/'fit02'
    cfg=read(fit/'run.json')
    assert digest(fit/'predictions.jsonl')==cfg['sha']
    assert digest(Path(__file__).with_name('estimate.py'))==cfg['entry']
    data=rows(fit/'predictions.jsonl')
    raw=[t for t in rows(root/'input01/attempts.jsonl') if t['month']>=202101]
    x=np.asarray([v.pop('features') for v in raw])
    assert all({k:w for k,w in v.items() if k!='p'}==t for v,t in zip(data,raw,strict=True))
    base=np.array([v['p']['base'] for v in data])
    for i,rec in enumerate(cfg['trees']):
        f=fit/f'tree{i}.joblib'
        assert digest(f)==rec['sha']
        tree=joblib.load(f)
        p=tree.predict_proba(x)[:,1]
        if not i:assert np.array_equal(base,p)
        else:assert all(v['p']['refit'+str(i)]==w for v,w in zip(data,p) if v['month']>rec['end'])
    for k in ['cal','fixed','live','raw']:
        models,p=adapt(raw,base,k,3,cfg['heads'][k])
        assert np.array_equal(p,[v['p'][k] for v in data])
    # All target labels at the last time and every later observation can change
    # without changing any probability up to and including that instant.
    cutoff=next(i for i,t in enumerate(raw) if t['month']==202105)
    ts=raw[cutoff]['when']
    end=next(i for i,t in enumerate(raw) if t['when']>ts)
    flip=[dict(t,y=1-t['y']) if t['when']>=ts else t for t in raw]
    _,p=adapt(flip,base,'live',3,cfg['heads']['live'])
    assert np.array_equal(p[:end],[v['p']['live'] for v in data[:end]])
    skill=root/'skill01'
    groups=read(skill/'split.json')
    q=defaultdict(set)
    for u,v in groups.items():q[v['q']].add(v['group'])
    assert len(groups)==420 and len(q)==112 and all(len(v)==1 for v in q.values())
    for name in ['live','fixed']:
        candidates=rows(skill/(name+'_pairs.jsonl'))
        for c in candidates:
            assert groups[c['id']]['group']==2*(c['round']-1) and c['a']['source']!=c['b']['source']
            assert c['a']['keys']==c['b']['keys'] and c['a']['bad'] and not c['b']['bad']
    stats=Counter()
    for a,b,c in zip(rows(root/'scope01/all.jsonl'),rows(skill/'live.jsonl'),rows(skill/'fixed.jsonl'),strict=True):
        assert a['row']==b['row']==c['row']
        assert b['text']==c['text']==a['arms']['first']['text']
        z=a['body']
        for e in b['changes']:
            pos=e['at']
            assert z[pos:pos+2]=='刚才' and e['replacement']=='之前' and min(e['gap'])>1 and max(e['gap'])>24
            z=z[:pos]+'之前'+z[pos+2:]
        assert z==b['text']
        stats.update(n=1,edited=int(z!=a['body']),tokens=len(b['changes']))
    assert stats['n']==2626 and stats['edited']==277
    write(out/'proof.json',dict(edited=stats,weights_reloaded=4,replayed=len(raw),flip_boundary=ts,same=end,
               initial=read(root/'audit01/summary.json')['verified'],separate_questions=len(q),
               testhash=digest(__file__),expert=False))
    print(stats,'replayed',len(data),'same',end)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
