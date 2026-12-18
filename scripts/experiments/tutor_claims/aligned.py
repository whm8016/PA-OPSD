"""Zero-update only. Score both continuations at the same positions."""
def compare(xs, original, pad):
    n=max(len(x['target']) for x in xs)
    # The model sees the last real token of a short target only at the
    # unscored extra position. All scored logits have the original prefixes.
    expanded=[dict(x,target=x['target']+[pad]*(n-len(x['target']))) for x in xs]
    logits,targets=original(expanded)
    for i,x in enumerate(xs):
        targets[i,len(x['target']):]=-100
    return logits,targets

if __name__=='__main__':
    import sys,torch
    import torch.nn.functional as F
    import train as t
    e=t.e
    stage=sys.argv[1]
    assert stage in ('confirm02','gate01','dev01','original01') and __debug__
    e.load()
    original=e.forward
    def aligned(xs):
        if not all(x['target'][0]==xs[0]['target'][0] for x in xs):
            assert len(set(len(x['target']) for x in xs))==1
            return original(xs)
        assert len(xs)==8 and len(set(len(x['target']) for x in xs))==2
        z,y=compare(xs,original,e.tok.eos_token_id)
        ce=F.cross_entropy(z.transpose(1,2),y,reduction='none')
        vals=[c[:len(x['target'])].tolist() for x,c in zip(xs,ce,strict=True)]
        gap=max(abs(vals[j][0]-vals[j+1][0]) for j in range(0,8,2))
        t.add(t.O/'equal.jsonl',dict(key=xs[0]['block'],gap=gap,ce=vals))
        assert gap<1e-5,gap
        return z,y
    if stage!='original01':e.forward=aligned
    t.write(t.O/'run.json',dict(stage=stage,code={n:t.digest(n) for n in
        ['engine.py','task.py','train.py','blocks.py','objective.py','run.sh','aligned.py','run_aligned.sh']},
        seed=1216,lr=t.LR,cells=4,choices=2,batch=8,gradient_accumulation=1,
        updates=0,aligned=stage!='original01',held=['答对了','答错了'],free_limit=192,free_batch=16,
        recovery=t.digest('adapter_hashes.json')))
    with torch.no_grad():
        if stage=='confirm02':t.preflight()
        else:
            # Interrupted job has no done.json. Verify each returned checkpoint
            # against the independent audit before and after the read.
            mode=stage[:-2]
            data=t.rows(t.P/(mode+'.jsonl'))
            expected=t.read('adapter_hashes.json')
            for arm in ['start']+t.ARMS:
                path=e.START if arm=='start' else t.Path('../fit01/result')/(arm+'3')
                assert t.digest(path/e.W)==expected[arm]
                e.restore(path)
                t.write(t.O/(arm+'_model.json'),dict(sha=t.digest(path/e.W)))
                if mode=='original':e.infer(data,arm+'_A',192,16)
                else:
                    for rev in [False,True]:t.probe(data,arm+str(int(rev)),'held',rev)
                assert t.digest(path/e.W)==expected[arm]
                e.audit(path,True)
            t.write(t.O/'done.json',dict(n=len(data),steps=0,api=0))
