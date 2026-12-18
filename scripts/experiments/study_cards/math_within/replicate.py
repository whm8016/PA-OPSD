"""Retrospective transfer of the fixed aggregation choices to the original 20 text tasks."""
from .exact import BASE,Path,sys,sha,json,read,load,verified
from collections import defaultdict
import numpy as np,hashlib

def run(out):
    gate=BASE.parent/'evidence_gate_20261216_r1'
    source=BASE.parent/'step_guard_20261216_r1/encode01'
    reader=gate/'math_inputs02/math01'
    pack=reader.parent/'pack01'
    verify=verified(source)
    assert verify['lock']==verified(reader)['key']==verified(BASE/'cpu01/math01')['key']
    assert load(reader/'config.json')['data']==sha(pack/'done.json')
    verified(pack);verified(gate/'math_labels01')
    prompts=read(gate/'full_panel01/dev.jsonl')
    assert sha(gate/'audit_full01/paired.jsonl')==load(gate/'audit_full01/verified.json')['hashes']['paired.jsonl']
    full=read(gate/'audit_full01/paired.jsonl')
    lookup={}
    for a,b in zip(read(source/'input.jsonl'),read(source/'rows.jsonl'),strict=True):
        if a['split']=='dev' and a['i']==0:
            lookup[(a['j'],a['digest'])]=(a['question'],a['steps'],b['logits'])
    for a,b in zip(read(pack/'drafts.jsonl'),read(reader/'rows.jsonl'),strict=True):
        assert (a['j'],a['i'],a['digest'])==(b['j'],b['i'],b['digest'])
        lookup[(a['j'],a['digest'])]=(a['question'],[s for s in a['text'].splitlines() if s.strip()],b['logits'])
    groups=defaultdict(dict)
    for v in read(gate/'math_labels01/rows.jsonl'):
        i=v['number']-1
        z=full[i][v['arm']]
        assert hashlib.sha256(z['text'].encode()).hexdigest()==v['digest']
        q,steps,scores=lookup[(i,v['digest'])]
        assert steps==[s for s in z['text'].splitlines() if s.strip()] and len(scores)==len(steps)
        assert q==prompts[i]['public'][1]['content'].split('\n知识点:')[0].split('\n',2)[2]
        groups[i][v['label']]=dict(code=v['code'],last=scores[-1],low=min(scores),mean=sum(scores)/len(scores),refs=z['refs'],safe=z['safe'])
    assert len(groups)==20 and sum(map(len,groups.values()))==59
    stats={}
    for restrict in [False,True]:
        pairs=[]
        for i,items in groups.items():
            comparisons=[(a,b) for a in items.values() for b in items.values() if a['code']=='P' and b['code']=='E'
                and (not restrict or (a['safe'] and b['safe'] and a['refs']==b['refs']))]
            if not comparisons:continue
            pairs.append(dict(number=i+1,n=len(comparisons),**{k:sum((a[k]>b[k])+.5*(a[k]==b[k]) for a,b in comparisons)/len(comparisons) for k in ['last','low','mean']}))
        if not restrict:assert len(pairs)==8
        v={k:float(np.mean([t[k] for t in pairs])) for k in ['last','low','mean']}
        print(restrict,len(pairs),v)
        stats['fixed' if restrict else 'all']=dict(n=len(pairs),by_question=pairs,accuracy=v)
    out.mkdir()
    (out/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False),'utf8')
    (out/'done.json').write_text(json.dumps(dict(api=0,key=verify['lock'],code=sha(Path(__file__)),
        sources=[sha(p/'done.json') for p in [source,reader,gate/'math_labels01']],hashes={'results.json':sha(out/'results.json')})),'utf8')
if __name__=='__main__':run(BASE/sys.argv[1])
