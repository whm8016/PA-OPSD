"""Require actual signed-off crossover judgments before any training."""
from .bank import *
import math
def run(o,stage):
    o.mkdir();b=o.parent;root=b/stage;d=root/'result';panel=b/(stage+'_in')
    r=read(root/'returned.json')
    assert r['rc']=='0' and r['sha']==digest(root/'return.tar')
    c=read(d/'config.json');m=read(panel/'manifest.json');done=read(d/'done.json')
    assert c['input']==digest(panel/'manifest.json') and c['stage']==stage==m['stage']
    assert c['parent']==m['parent'] and c['lr']==m['lr'] and c['seed']==m['seed']==1216
    assert done['worker']==m['code']['worker.py']==digest(root/'worker.py')
    assert c['code'][0]==digest(root/'engine.py')==digest(B/'drop01/engine.py')
    assert c['plan']==digest(b/'方案.md')==m['plan']
    assert (done['main_batch'],done['extra_batch'],done['cross_batch'])==(16,6,1)
    for folder,h in [(d,done['hashes']),(panel,m['files'])]:
        for k,v in h.items():assert digest(folder/k)==v
    tok=Tokenizer.from_file(str(TOK))
    choice=read(panel/'choice.json')
    def check(file,base):
        refs=rows(panel/(base+'.jsonl'));out=rows(d/(file+'.jsonl'))
        for t,v in zip(refs,out,strict=True):
            for k in ('prompt','id','prediction'):assert t[k]==v[k]
            assert len(v['tokens'])<=192 and tok.decode(v['tokens'])==v['content']
        return out
    report=dict(plan=c['plan'],seed=c['seed'],api=0,stage=stage,worker=done['worker'])
    if m['kind']=='probe':
        for tag in ('full','omit149'):
            out=check(tag,'train')
            refs=rows(panel/(tag+'_ref.jsonl'))
            assert len(out)==16 and all(t['tokens']==v['tokens'] and t['content']==v['content'] for t,v in zip(refs,out,strict=True))
        assert len(check('initial_extra','extra'))==6
        mask=rows(d/'cross.jsonl');assert len(mask)==4
        assert {(r['model'],r['operator']) for r in mask}=={(k,j) for k in ('full','omit149') for j in ('mul','add')}
        for r in mask:
            assert r['tokens'][:65]==choice['prefix']+[choice['positive' if r['operator']=='mul' else 'negative']]
            assert tok.decode(r['tokens'])==r['content'] and len(r['tokens'])<=192 and r['id']==refs[13]['id']
            print(r['model'],r['operator'],r['content'][len(tok.decode(choice['prefix'])):])
        review=b/(stage+'_review.json')
        report.update(restored=32,crossed=False,cross=digest(d/'cross.jsonl'))
        if not review.is_file():
            write(o/'pending.json',report);return
        a=read(review)
        assert a['cross']==report['cross'] and len(a['valid_equation'])==4 and all(type(x)==bool for x in a['valid_equation'])
        report.update(crossed=all((r['operator']=='mul')==v for r,v in zip(mask,a['valid_equation'])),review=digest(review))
    else:
        assert read(b/'audit_probe01/passed.json')['crossed']
        for tag in ('pair','token','equation','legacy'):
            x=read(d/(tag+'_receipt.json'))
            assert x['count']==1 and x['frozen'] and x['delta']>0 and x['err']<2e-6 and x['lr']==1e-5
            assert x['norm']>0 and math.isfinite(x['norm']) and x['shift']<2.5
            assert x['prefix']==choice['old_prefix' if tag=='legacy' else 'prefix']
            assert x['labels']==dict(pair=[choice['positive']],token=[choice['positive']],equation=choice['equation'],legacy=choice['old'])[tag]
            assert all(g>0 for g in x['grad'][0]) and len(x['grad'][0])==len(x['labels'])
            if tag=='pair':assert x['nz']==2
            assert len(check(tag,'train'))==16 and len(check(tag+'_extra','extra'))==6
        report.update(arms=4,n=88)
    write(o/'passed.json',dict(report,passed=True))
    print(report)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
