from .train_panel import *
from ..tutor_order.audit import diagnose
from ..tutor_admit.assess import blind
from ..tutor_claim.audit import verify_output
import math
def audit(o,stage):
    b=o.parent;root=b/stage;src=b/(stage+'_in');d=root/'result'
    assert read(root/'returned.json')==dict(rc='0',sha=digest(root/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert c['stage']==m['stage']==stage and c['input']==digest(src/'manifest.json')
    assert digest(START)==c['parent']==m['parent']
    assert c['plan']==m['plan']==digest(b/'训练计划.md') and m['admission']==digest(b/'admission.json')
    assert m['arms']==allowed(b) and m['reviews']==digest(b/'train_advice01/answers.jsonl')
    for k in ['parent','base','code','seed','bf16','torch','tf','peft']:assert c[k]==read(b/'fit01/result/config.json')[k]
    assert m['code']['worker.py']==digest(HERE/'learn.py')==done['entry']
    assert m['code']['objective.py']==digest(HERE/'objective.py')
    for path,files in [(root,m['code']),(src,m['files']),(d,done['sha'])]:
        for f,h in files.items():assert digest(path/f)==h
    n=m['steps'];arms=m['arms'];assert n==(1 if stage=='fit04' else 12)
    assert done['steps']==n and done['api']==0 and done['penalty']==1.05 and c['lr']==1e-5
    assert done['bs']==4
    train=rows(src/'train.jsonl');check=rows(src/'check.jsonl')
    assert train==records(b)[:2*n] and check==(data(b)['gate'][:4] if n==1 else data(b)['reserve'])
    tr=rows(d/'trace.jsonl');steps=rows(d/'steps.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    assert len(tr)==len(arms)*2*n and len(steps)==len(arms)*n
    receipts={}
    for arm in arms:
        us=[t for t in tr if t['tag']==arm];vs=[t for t in steps if t['tag']==arm]
        for j,(t,x) in enumerate(zip(train,us,strict=True)):
            assert t['i']==x['i'] and t['id']==x['id'] and j//2==x['step']
            assert x['tokens']==len(x['roll']) and 0<x['tokens']<=160
            assert tok.decode(x['roll'],skip_special_tokens=True)==x['text']
            assert 0<x['entries']<=x['tokens'] and x['error']<1e-6 and x['grad']>0 and x['loss']>=-1e-5
            assert math.isfinite(x['loss']) and math.isfinite(x['grad'])
        for j,x in enumerate(vs):
            assert x['step']==j and x['lr']==1e-5 and x['norm']>0 and math.isfinite(x['norm'])
            assert x['ids']==[t['i'] for t in train[j*2:j*2+2]]
        v=read(d/(arm+'_receipt.json'))
        assert v['frozen'] and v['count']==n and v['delta']>0 and v['effective']>0
        assert v['sha']==digest(d/arm/'adapter_model.safetensors')!=m['parent']
        receipts[arm]=dict(**v,tokens=sum(x['tokens'] for x in us),err=max(x['error'] for x in us),direct=sum(x['entries'] for x in us))
        print(arm,receipts[arm])
    assert len({tuple(tuple(x['roll']) for x in tr if x['tag']==k and x['step']==0) for k in arms})==1
    allout={k:rows(d/(k+'.jsonl')) for k in ['plain']+arms}
    for ys in allout.values():
        for t,y in zip(check,ys,strict=True):verify_output(t,y,tok,192)
    o.mkdir();diagnose(o,check);write(o/'updates.json',receipts)
    blind(o,check,allout)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
