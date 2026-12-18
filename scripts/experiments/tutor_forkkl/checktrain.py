from .train import *
from .pack import unpack,sha
from ..tutor_admit.assess import blind
from ..tutor_claim.audit import verify_output
from ..tutor_order.audit import diagnose
import math
def audit(o,stage):
    b=o.parent;root=b/stage;src=b/(stage+'_in');d=root/'result';weights=b/('weights_'+stage)
    assert read(root/'returned.json')==dict(rc='0',sha=digest(root/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert c['stage']==m['stage']==stage and c['input']==digest(src/'manifest.json')
    assert digest(START)==c['parent']==m['parent'] and m['labels']==digest(BASE/'feedback01/details.jsonl')
    assert c['plan']==m['plan']==digest(b/'训练.md') and read(weights/'passed.json')['parent']==m['parent']
    for k in ['parent','base','code','seed','bf16','torch','tf','peft']:assert c[k]==read(BASE/'fit05/result/config.json')[k]
    assert m['code']['worker.py']==digest(HERE/'learn.py')==done['entry'] and m['code']['objective.py']==digest(HERE/'objective.py')
    for path,files in [(root,m['code']),(src,m['files']),(d,done['sha'])]:
        for k,h in files.items():assert digest(path/k)==h
    N=m['steps'];arms=m['arms']
    assert N in [1,8] and arms==(['live'] if N==1 else ['full','fixed','live'])
    assert done['steps']==N and done['api']==0 and done['penalty']==1.05 and c['lr']==1e-5 and done['bs']==8
    train,dev=items();train=train[:2*N];dev=dev[:8 if N==1 else 48]
    assert train==rows(src/'train.jsonl') and dev==rows(src/'check.jsonl')
    tr=rows(d/'trace.jsonl');steps=rows(d/'steps.jsonl');prior=rows(d/'prior.jsonl')
    assert len(tr)==2*N*len(arms) and len(steps)==N*len(arms) and len(prior)==N
    tok=Tokenizer.from_file(str(TOK));out={}
    for k in arms:
        us=[x for x in tr if x['tag']==k];vs=[x for x in steps if x['tag']==k]
        for j,(t,x) in enumerate(zip(train,us,strict=True)):
            assert x['i']==t['i'] and x['id']==t['id'] and x['step']==j//2==prior[j//2]['step']
            assert x['tokens']==len(x['roll'])==len(x['mass'])==len(x['tv']) and 0<x['tokens']<=160
            assert x['copy']==(x['roll'] if k=='live' else prior[j//2]['roll'][j%2])
            assert tok.decode(x['roll'],skip_special_tokens=True)==x['text']
            old=t['teacher'][2]['content'];copied=tok.decode(x['copy'],skip_special_tokens=True)
            assert locked.messages(t,old,copied,tok)['prompt']==x['cp']
            assert 0<x['direct']<=x['tokens'] and x['error']<1e-6 and x['grad']>0
            assert all(math.isfinite(z) for z in [x['loss'],x['grad'],x['first'],x['last']])
            assert all(0<=a<=v+1e-5<=1.0001 for a,v in zip(x['mass'],x['tv']))
        for j,x in enumerate(vs):
            assert x['step']==j and x['norm']>0 and math.isfinite(x['norm']) and x['lr']==1e-5 and x['ids']==[t['i'] for t in train[2*j:2*j+2]]
        h=read(d/(k+'_receipt.json'));assert h['count']==N and h['delta']>0 and h['effective']>0 and h['frozen']
        meta=read(weights/'passed.json')['arms'][k];path=weights/(k+'.delta.zst')
        assert digest(path)==meta['archive'] and sha(unpack(START.read_bytes(),path.read_bytes()))==meta['model']==h['sha']!=m['parent']
        out[k]=dict(**h,tokens=sum(x['tokens'] for x in us),direct=sum(x['direct'] for x in us),maxerr=max(x['error'] for x in us),
            changed=sum(x['copy']!=prior[j//2]['roll'][j%2] for j,x in enumerate(us)),mass=sum(sum(x['mass']) for x in us))
        print(k,out[k])
    allout={k:rows(d/(k+'.jsonl')) for k in ['plain']+arms}
    for ys in allout.values():
        for t,y in zip(dev,ys,strict=True):verify_output(t,y,tok,192)
    if N>1:
        short=b/'fit02/result'
        assert allout['plain'][:8]==rows(short/'plain.jsonl')
        for arm in ['live','fixed']:
            assert [dict(x,tag='live') for x in tr if x['tag']==arm and not x['step']]==rows(short/'trace.jsonl')
            assert [dict(x,tag='live') for x in steps if x['tag']==arm and not x['step']]==rows(short/'steps.jsonl')
        assert out['live']['changed']>0 and out['fixed']['changed']==out['full']['changed']==0
    o.mkdir();diagnose(o,dev);write(o/'updates.json',out);blind(o,dev,allout)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
