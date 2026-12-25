"""Verify every input/token, recompute all 196 effective matrices on disk, create deployable release."""
from .common import *
from ..history_retrieval420.teaching import Harness
from ..history_retrieval420.live import cc,fields
from safetensors import safe_open
from transformers import AutoTokenizer
from sklearn.metrics import classification_report,confusion_matrix
from statistics import mean,median
import math,sys,shutil,zipfile,numpy as np
from collections import Counter
out=Path(sys.argv[1]);R=out.parent;mode=sys.argv[2]
assert mode in ('smoke','formal')
d=R/'pack01/v4'
run=R/('train01_'+mode);p=run/'result'
receipt=read(p/'receipt.json');checked=read(run/'checked.json');info=read(run/'verified.json')
assert sha(run/'return.tgz')==read(run/'transfer.json')['sha']
n=4 if mode=='smoke' else 420;m=4 if mode=='smoke' else 140
code=read(p/'config.json');g=read(p/'generate/config.json')
prior=read(CTRL/'config.json')
assert all(code[k]==prior[k] for k in ('base','code','seed','init_seed','lr','batch','arm'))
assert code['mode']==mode and code['ids']==prior['ids'][:n] and code['dev']==prior['dev'][:m]
assert code['entry']==sha(d/'runner.py') and code['pin']==g['manifest']==sha(d/'manifest.json')
adapter=p/'adapter';file=adapter/'adapter_model.safetensors';cfg=read(adapter/'adapter_config.json')
assert checked['adapter']==info['sha']==g['adapter_sha256']==sha(file)!=PIN
assert g['max_new_tokens']==192 and g['batch_size']==1 and g['greedy']
assert cfg['r']==8 and cfg['lora_alpha']==16 and len(cfg['target_modules'])==7
assert len(receipt['norms'])==196 and receipt['reload']
dump(out/'config.json',dict(mode=mode,train=sha(d/'sft420.jsonl'),dev=sha(d/'dev.jsonl'),source=sha(Path(__file__)),model=checked['adapter'],protocol=checked['protocol']))
count=0;diff={}
with safe_open(file,framework='np') as f:
    assert len(f.keys())==392
    for name,t in receipt['norms'].items():
        u,v=[f.get_tensor(name+'.lora_'+k+'.weight').astype('float64') for k in ('A','B')]
        count+=u.size+v.size
        assert u.shape[0]==v.shape[1]==8 and u.shape[1]*v.shape[0]==t['weight_elements']
        norm=math.sqrt(np.sum((v.T@v)*(u@u.T)))*cfg['lora_alpha']/cfg['r']
        assert math.isclose(norm,t['frobenius'],rel_tol=1e-8) and math.isfinite(norm) and norm>0
        diff[name]=dict(norm=norm,gap=abs(norm-t['frobenius']))
assert count==20185088
dump(out/'layers.json',diff)
tr=rows(p/'rollouts.jsonl');dev=rows(p/'generate/responses.jsonl')
train=rows(d/'sft420.jsonl');public=rows(d/'dev.jsonl')
tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
log=rows(p/'steps.jsonl'); assert len(log)==n//4
raw={q['sample_id']:cc.unpack(q) for q in rows(PUBLIC)}
labels={z['key']:z['label'] for z in rows(B/'harness_review_20261222_r1/measure01/dev.jsonl')}
for i,(ans,item) in enumerate(zip(tr,train[:n],strict=True)):
    text=tok.apply_chat_template(item['public'],tokenize=False,add_generation_prompt=True)
    assert ans['prompt']==tok.encode(text,add_special_tokens=False)
    assert ans['prompt']+ans['tokens']==tok.encode(text+item['content']+tok.eos_token,add_special_tokens=False)
    assert ans['id']==item['id'] and ans['tokens'][-1]==151645 and 'teacher' not in ans and math.isfinite(ans['loss'])
    if i%4==0:
        st=log[i//4]
        assert st['active_groups']==4 and st['batch']==i//4+1 and len(st['direct_grad'])==len(ans['tokens'])
        assert st['tokens']==sum(len(a['tokens']) for a in tr[i:i+4])
        assert st['updated'] and st['base_equal'] and min(st['direct_grad'])>0 and st['grad']>0 and st['logit_delta']>0
assert len(tr)==n and len(dev)==m
predictions=[];review=[]
for i,(ans,x,card) in enumerate(zip(dev,public[:m],rows(SRC['new'])[:m],strict=True),1):
    assert x['id']==ans['id']==card['id'] and x['public']==card['public'] and x['prediction']==ans['prediction']==card['prediction']
    t=tok.apply_chat_template(x['public'],tokenize=False,add_generation_prompt=True)
    assert ans['prompt']==tok.encode(t,add_special_tokens=False) and tok.decode(ans['tokens'],skip_special_tokens=True)==ans['content']
    assert not set(ans['tokens'][:-1])&{151643,151645}
    stopped=ans['tokens'][-1] in (151643,151645)
    assert stopped or len(ans['tokens'])==192
    cur,h=raw[x['id']]
    assert records(x)==[h[j-1] for j in card['positions']]
    predictions.append(dict(**x,protocol=checked['protocol'],content=ans['content']))
    review.append(dict(i=i,id=x['id'],current=cur,history=records(x),positions=card['positions'],gold=labels[x['id']],pred=x['prediction'],
        q=fields(cur)['qid'],content=ans['content'],n=len(ans['tokens']),stopped=stopped))
save(out/'predictions.jsonl',predictions);save(out/'review.jsonl',review)
gold=[r['gold'] for r in review];pr=[r['pred'] for r in review]
names=sorted(set(labels.values()))
dump(out/'diagnosis.json',dict(labels=names,matrix=confusion_matrix(gold,pr,labels=names).tolist(),report=classification_report(gold,pr,labels=names,output_dict=True,zero_division=0)))
stat=dict(samples=n,dev=m,layers=len(diff),updates=len(log),lora_parameters=count,adapter=sha(file),protocol=checked['protocol'],
   max_error=max(x['gap'] for x in diff.values()),norm=math.sqrt(sum(x['norm']**2 for x in diff.values())),
   first_loss=mean(z['loss'] for z in tr[:40]),last_loss=mean(z['loss'] for z in tr[-40:]),loss=checked['mean_loss'],
   tokens=sum(len(z['tokens']) for z in tr),length=mean(z['n'] for z in review),capped=sum(not z['stopped'] for z in review),empty=receipt['empty'],
   min_direct=info['min_direct'],min_grad=min(z['grad'] for z in log),peak=info['peak'],sample=sha(out/'predictions.jsonl'))
if mode=='formal':
    assert n==420 and stat['tokens']==69574 and m==140 and receipt['empty']==0
    release=out/'SFT420-teaching-v4';release.mkdir()
    shutil.copytree(NEW/'bundle',release/'bundle')
    shutil.copytree(adapter,release/'adapter')
    dump(release/'adapter/harness.json',dict(protocol=checked['protocol'],sha256=sha(file),base=code['base'],manifest=code['pin']))
    runner=Harness(release/'bundle')
    assert runner.protocol==checked['protocol']==read(release/'adapter/harness.json')['protocol']
    assert sha(release/'adapter/adapter_model.safetensors')==stat['adapter']
    save(release/'example.jsonl',[dict(sample_id='example',question_info=review[0]['current'],history_info=raw[review[0]['id']][1])])
    assert runner.predict(rows(release/'example.jsonl')[0])['public']==public[0]['public']
    (release/'README.md').write_text((HERE/'deployment.md').read_text(encoding='utf8'),encoding='utf8')
    dump(release/'checksums.json',{str(f.relative_to(release).as_posix()):sha(f) for f in release.rglob('*') if f.is_file()})
    package=out/'SFT420-teaching-v4.zip'
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_STORED) as zipf:
        for f in release.rglob('*'):
            if f.is_file():zipf.write(f,arcname=f.relative_to(out).as_posix())
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
        for key,val in read(release/'checksums.json').items():
            assert hashlib.sha256(z.read(release.name+'/'+key)).hexdigest()==val
    stat['zip']=sha(package)
dump(out/'verified.json',stat)
print(stat)
