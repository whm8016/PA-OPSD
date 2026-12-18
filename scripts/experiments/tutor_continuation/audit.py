"""Check all local receipts, including step identity, raw generation lengths and exact prompts."""
from .plan import *
from ..tutor_inheritance.loss import weights
import torch
def run(o,stage):
    o.mkdir()
    b=o.parent;d=b/stage;f=d/'result';src=b/(stage+'_in')
    assert read(d/'returned.json')['rc']=='0' and read(d/'returned.json')['sha']==digest(d/'return.tar')
    m=read(src/'manifest.json');cfg=read(f/'config.json');setup=read(f/'setup.json')
    assert m['stage']==stage==cfg['stage'] and m['lr']==cfg['lr'] and cfg['input']==digest(src/'manifest.json')
    assert cfg['parent']==m['parent']==setup['snapshot'] and cfg['generation_batch']==16 and cfg['prefix']==0
    assert cfg['seed']==1216 and m['plan']==cfg['plan']==digest(b/'预注册.md')
    assert cfg['code'][0]==digest(d/'engine.py')==digest(b.parent/'tutor_transfer_20261216_r1/phase01/engine.py')
    assert setup['learn']==digest(S.parent/'tutor_transfer/learn.py')
    assert m['code']['worker.py']==digest(d/'worker.py')==setup['entry'] and m['code']['loss.py']==digest(d/'loss.py')==setup['loss']
    for folder,h in [(src,m['files']),(f,read(f/'done.json')['hashes'])]:
        for file,sha in h.items():assert digest(folder/file)==sha
    data=rows(src/'train.jsonl');conf=rows(src/'confirm.jsonl')
    traces=rows(f/'trace.jsonl')
    live='live' in m['arms']
    steps=3 if live else 9
    assert len(traces)==steps*len(m['arms'])
    tok=Tokenizer.from_file(str(TOK))
    def check(name,people):
        for t,r in zip(people,rows(f/(name+'.jsonl')),strict=True):
            assert t['id']==r['id'] and t['prompt']==r['prompt'] and t['prediction']==r['prediction']
            assert len(r['tokens'])<=192 and tok.decode(r['tokens'])==r['content']
    k=m['loaded'];n=k+steps
    if live:
        check('live_train',data)
        if k==0:
            for j in range(3):check('parent_c'+str(j+1),conf[j*6:j*6+6])
        else:check('previous_c'+str(k//3+1),conf[k*2:k*2+6])
    for tag,mode in m['arms'].items():
        rec=read(f/(tag+'_receipt.json'))
        assert rec['frozen'] and rec['count']==n and rec['loaded']==k and rec['delta']>0 and rec['effective']>0
        seq=read(src/(tag+'.json'))
        part=[r for r in traces if r['tag']==tag]
        assert len(part)==steps
        for j,s in enumerate(part):
            assert s['arm']==mode and s['number']==k+j+1
            assert max(s['raw_shift'],s['clear_shift'])<2.5
            assert s['err']<2e-6 and s['lr']==1e-5 and s['delta']>0
            losses=[]
            for r,t in zip(s['rows'],seq[j*2:j*2+2],strict=True):
                assert r['i']==t['i'] and [x for x in r['labels'] if x!=-100]==t['tail']
                assert all(len(r[name])==len(t['tail']) for name in ('raw','clear','w','after'))
                c,a=torch.tensor([r['clear']]),torch.tensor([r['raw']])
                assert torch.allclose(torch.tensor([r['w']]),weights(c,a,c>=0,mode))
                losses.append(float((c*torch.tensor(r['w'])).sum()))
                assert all(grad==0 for z,grad in zip(r['labels'],r['grad'],strict=True) if z==-100)
                assert max(r['grad'])>0
            assert abs(s['loss']-sum(losses)/2)<2e-5
        for j in (range(3) if n==9 else [k//3]):check(tag+'_c'+str(j+1),conf[j*6:j*6+6])
        print(tag,n,sum(len(r['tail']) for r in seq),rec['sha'][:12],rec['delta'])
    write(o/'passed.json',dict(stage=stage,n=n,passed=True,api=0,err=max(s['err'] for s in traces)))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
