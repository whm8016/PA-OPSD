"""Replay fixed-base draws, never draws sampled with the trained adapter."""
import argparse
from pathlib import Path
import cf_baseline as c

def replay(args):
    src=Path(args.cache)
    cfg=c.data.read_json(src/'config.json')
    assert cfg['args']['method']=='fixed' and cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert cfg['train']==c.PIN and cfg['selector']==c.SELECT and cfg['dev']==c.b.DEV
    assert cfg['args']['limit']==args.limit and cfg['args']['batch']==args.batch
    assert cfg['args']['seed']==args.seed and cfg['init']==42
    assert not cfg['args']['smoke']
    for k in ('cf_public','cf_loss'):
        assert cfg['source'][k]==c.data.digest(Path(k+'.py'))
    rows=c.data.read_jsonl(src/'inputs.jsonl')
    draws=c.data.read_jsonl(src/'rollouts.jsonl')
    assert len(rows)==len(draws)==188
    assert [r['id'] for r in rows]==cfg['ids']==[r['id'] for r in draws]
    assert c.data.read_json(src/'receipt.json')['steps']==47
    original=c.records
    def records(tok):
        real=original(tok)
        assert real==rows
        return real
    c.records=records
    it=iter(zip(rows,draws,strict=True))
    def sample(model,tok,prompts,limit,fixed):
        assert fixed
        model.train()
        result=[]
        for p in prompts:
            row,d=next(it)
            assert row['p']==p and len(d['tokens'])<=limit and tok.decode(d['tokens'])==d['response']
            result.append(d['tokens'])
        return result
    c.b.sample=sample
    c.run(args)
    if not args.smoke:assert next(it,None) is None
    c.data.write_json(Path(args.name)/'cache.json',{str(f):c.data.digest(f) for f in
        [src/'inputs.jsonl',src/'rollouts.jsonl',src/'config.json',Path(__file__)]})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('cache')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--smoke',action='store_true')
    p.set_defaults(batch=4,limit=96,method='uniform_fixed',lr=5e-5)
    replay(p.parse_args())