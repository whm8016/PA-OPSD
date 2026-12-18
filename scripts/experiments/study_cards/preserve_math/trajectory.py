"""Separate the forced positioning test from unconstrained, matched rollouts."""
from .panel import *
from ..batch_cross.panel import verify
from .compare import ARMS
from os.path import commonprefix
import statistics
from collections import Counter

def run(out):
    out.mkdir()
    v=read(BASE/'audit_fit01/verified.json')
    root=BASE/v['stage']/'result'
    assert v['done']==digest(root/'done.json')
    checked(root)
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    train=rows(BASE/'panel01/repair.jsonl')+rows(BASE/'panel01/keep.jsonl')
    raw={r['id']:r for r in rows(ORIG/'rollouts.jsonl')}
    assert digest(ORIG/'rollouts.jsonl')==checked(SOURCE/'reach01')['raw']
    stats={}
    for a in ARMS:
        data=rows(root/(a+'_free.jsonl'))
        probe=rows(root/('batch_parent.jsonl' if a=='parent' else a+'_batch.jsonl'))
        outrows=[]
        for i,(x,y,z) in enumerate(zip(train,data,probe,strict=True)):
            verify(tok,x,y)
            assert x['id']==z['id'] and x['tokens'][0]==z['target']
            n=len(x['context']);ids=y['tokens'];r=raw[x['id']]
            assert r['prompt']==x['prompt'] and r['tokens'][:n]==x['context']
            assert r['tokens'][n]==x.get('bad',z['target'])
            reach=len(commonprefix([x['context'],ids]))
            next_id=ids[n] if reach==n and n<len(ids) else None
            tag='early' if reach<n else 'end' if next_id is None else 'good' if next_id==z['target'] else 'bad' if next_id==x.get('bad') else 'other'
            row=dict(arm=a,id=x['id'],q=x['q'],task=x['task'],prefix=n,common=reach,tag=tag,
                same_text=y['content'].startswith(tok.decode(x['context'])),target=tok.decode(x['tokens']),
                output=y['content'],forced_ce=z['ce'],forced_top=z['top']==z['target'],margin=z['margin'])
            outrows.append(row)
            add(out/'examples.jsonl',row)
        stats[a]={}
        for task in ('repair','keep'):
            sub=[x for x in outrows if x['task']==task]
            assert len(sub)==16
            stats[a][task]=dict(n=len(sub),tags=Counter(x['tag'] for x in sub),
                text_reached=sum(x['same_text'] for x in sub),median=statistics.median(x['common'] for x in sub),
                ce=statistics.mean(x['forced_ce'] for x in sub),top=sum(x['forced_top'] for x in sub),
                wins=sum(x['margin']>0 for x in sub) if task=='repair' else None,
                margin=statistics.mean(x['margin'] for x in sub) if task=='repair' else None)
    print(stats)
    write(out/'stats.json',stats)
    write(out/'done.json',dict(api=0,source=v['done'],code=digest(__file__),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
