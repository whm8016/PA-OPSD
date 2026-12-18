"""Reconcile real 7B forward coverage, same-prefix free generation and gradient steps."""
from .plan import *
from ..tutor_branch.source import truth,Tokenizer,TOK
def run(o,stage):
    import torch
    from .loss import weights
    o.mkdir()
    b=o.parent;d=b/stage;f=d/'result';src=b/(stage+'_in')
    assert read(d/'returned.json')['rc']=='0' and read(d/'returned.json')['sha']==digest(d/'return.tar')
    m=read(src/'manifest.json');cfg=read(f/'config.json');setup=read(f/'setup.json')
    assert m['stage']==stage==cfg['stage'] and m['lr']==cfg['lr'] and cfg['input']==digest(src/'manifest.json')
    assert cfg['parent']==m['parent']==setup['snapshot'] and cfg['generation_batch']==16 and cfg['prefix']==0
    assert cfg['seed']==1216 and m['plan']==cfg['plan']==digest(b/'短批约定.md')
    assert cfg['code'][0]==digest(d/'engine.py')==digest(PRE/'phase01/engine.py')
    assert setup['learn']==digest(Path(__file__).parent.parent/'tutor_transfer/learn.py')
    assert m['code']['worker.py']==digest(d/'worker.py')==setup['entry'] and m['code']['loss.py']==digest(d/'loss.py')==setup['loss']
    for folder,h in [(src,m['files']),(f,read(f/'done.json')['hashes'])]:
        for file,sha in h.items():assert digest(folder/file)==sha
    data=rows(src/'train.jsonl');examples=rows(src/'pairs.jsonl')
    probe=m['mode']=='probe'
    traces=rows(f/'trace.jsonl')
    assert len(traces)==(3 if probe else 4)
    base=traces if probe else rows(b/'probe02/result/trace.jsonl')
    for j,s in enumerate(traces):
        assert s['arm']==('probe' if probe else MODES[j])
        assert s['raw_shift']<2.5 and s['clear_shift']<2.5
        if not probe:
            assert s['err']<2e-6 and s['lr']==1e-5 and s['effective']>0 and s['delta']>0
            rec=read(f/(s['arm']+'_receipt.json'))
            assert rec['count']==1 and rec['delta']==s['delta'] and rec['frozen']
        k=j if probe else 0
        losses=[]
        for r,t,g in zip(s['rows'],examples[k*2:k*2+2],base[k]['rows'],strict=True):
            assert r['i']==t['i']==g['i'] and [x for x in r['labels'] if x!=-100]==t['tail']
            assert all(len(r[name])==len(t['tail']) for name in ('raw','clear','w'))
            c,a=torch.tensor([r['clear']]),torch.tensor([r['raw']])
            assert torch.isfinite(c).all() and torch.isfinite(a).all()
            assert torch.allclose(torch.tensor([r['w']]),weights(c,a,c>=0,s['arm'] if not probe else 'ce'))
            losses.append(float((c*torch.tensor(r['w'])).sum()))
            if not probe:
                assert r['clear']==g['clear'] and r['raw']==g['raw']
                assert all(grad==0 for z,grad in zip(r['labels'],r['grad'],strict=True) if z==-100)
                assert max(r['grad'])>0 and len(r['after'])==len(t['tail'])
        assert abs(s['loss']-sum(losses)/2)<2e-5
    baseline=rows(PRE/'phase03/result/live_train.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    for tag in ['parent'] if probe else m['arms']:
        for t,r,p in zip(data[:32],rows(f/(tag+'.jsonl')),baseline[:32],strict=True):
            assert t['id']==r['id']==p['id'] and t['prompt']==r['prompt']==p['prompt']
            assert t['prediction']==r['prediction']==p['prediction'] and len(r['tokens'])<=192
            assert tok.decode(r['tokens'])==r['content']
            if probe:assert r['tokens']==p['tokens']
            add(o/'generated.jsonl',dict(tag=tag,i=t['i'],text=r['content'],correct_first=bool(truth(t,r['content'])),limit=len(r['tokens'])==192))
    stats=dict(stage=stage,parent=cfg['parent'],code=setup['entry'],loss=setup['loss'],passed=True,rows=len(traces)*2,
        generated=len(rows(o/'generated.jsonl')),api=0)
    write(o/'passed.json',stats);print(stats)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
