"""Receipt and causal label-position checks performed before scoring or training a child."""
from .prepare import *
from .assess import blind,labels,stats
from ..tutor_repair.task import status
import math
def verify(o,stage):
    b=o.parent;f=b/stage;d=f/'result';s=b/(stage+'_in');o.mkdir()
    assert read(f/'returned.json')==dict(rc='0',sha=digest(f/'return.tar'))
    m=read(s/'manifest.json');z=read(d/'done.json');cfg=read(d/'config.json');setup=read(d/'setup.json')
    assert z['entry']==setup['entry']==m['code']['worker.py']==digest(f/'worker.py')
    assert cfg['input']==digest(s/'manifest.json') and cfg['plan']==m['plan']==digest(b/'循环方案.md')
    assert cfg['seed']==m['seed']==setup['seed']==1216 and cfg['stage']==m['stage']==stage
    assert cfg['code']==read(b/'fit02/result/config.json')['code'] and cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert cfg['parent']==m['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert m['arms']==setup['arms'] and setup['grad_acc']==1 and setup['batch']==2 and setup['dev']==16 and setup['feedback']==12
    for path,h in z['hashes'].items():assert digest(d/path)==h
    for path,h in m['files'].items():assert digest(s/path)==h
    ts=rows(s/'train.jsonl');ds=rows(s/'dev.jsonl');idx={t['i']:t for t in ts}
    assert len(ts)==len(idx)==24 and ts==rows(b/'bank02/train.jsonl') and ds==rows(PRE/'panel01/dev.jsonl')
    tok=Tokenizer.from_file(str(TOK));feedback={};receipts={};n_steps=0
    if m['kind']=='read':
        assert not m['arms'] and not (d/'steps.jsonl').exists() and cfg['lr']==0
        assert digest(s/'replay.jsonl')==digest(b/'fit02_in/replay.jsonl')
        for t,y in zip(rows(s/'replay.jsonl'),rows(d/'replay.jsonl'),strict=True):
            verify_output(t,y,tok,192);assert y['tokens']==t['expected']
        feedback['parent']=True
    else:
        steps=rows(d/'steps.jsonl')
        for name,arm in m['arms'].items():
            dec=b/arm['decisions']/'decisions.jsonl'
            assert arm['dec_sha']==digest(dec)
            batches=batch_plan(ts,{x['i']:x['mode'] for x in rows(dec)},m['round'],name)
            if m['kind']=='short':batches=batches[:1]
            assert batches==arm['batches']
            prev=arm['prior']
            if prev:
                assert prev==read(b/prev['stage']/'result'/(prev['name']+'_receipt.json'))
                assert read(b/('audit_'+prev['stage'])/'ok.json')['passed']
            r=read(d/(name+'_receipt.json'))
            assert r['frozen'] and r['stage']==stage and r['name']==name and r['loaded']==(prev['count'] if prev else 0)
            assert r['count']==r['loaded']+len(batches) and r['lr']==m['lr']==cfg['lr']==1e-5 and r['delta']>0 and r['effective']>0
            assert r['sha']!=(prev['sha'] if prev else m['parent']) and r['state']
            ss=[x for x in steps if x['tag']==name];n_steps+=len(ss)
            for j,(pair,x) in enumerate(zip(batches,ss,strict=True)):
                assert x['j']==j and x['ids']==[v['i'] for v in pair] and 0<x['norm']<math.inf and x['lr']==1e-5
                assert x['err']<2e-6 and x['tokens']==sum(len(idx[t['i']]['step']) for t in pair)
                if not j:assert x['shift']<2.5 and math.isfinite(x['after'])
                for v,y,w,g,part in zip(pair,x['labels'],x['weights'],x['gn'],x['part'],strict=True):
                    t=idx[v['i']];n=len(t['step']);a=t['boundary'];left=len(y)-n
                    assert left>=0 and y==[-100]*left+t['step'] and y[-1]==151645
                    assert all(u==0 for u in w[:left]+g[:left]) and min(part)>0
                    assert abs(sum(w)*2-1)<1e-5 and abs(sum(w[left:left+a])*2-v['mass'])<1e-5
                    assert tok.decode(y[left:left+a])==t['history'] and tok.decode(y[left+a:])==t['hint']
                    add(o/'supervision.jsonl',dict(name=name,step=j,i=t['i'],history=v['mass'],direct_norm=part,
                          history_logits=[len(t['prompt'])-1,len(t['prompt'])+a-2],hint_logits=[len(t['prompt'])+a-1,len(t['prompt'])+n-2],n=n))
            if m['round']==1 and m['kind']=='train' and name=='live':
                old=rows(b/m['smoke']/'result/steps.jsonl')[0]
                assert all(ss[0][k]==old[k] for k in ['ids','weights','labels','tokens','lr'])
                assert abs(ss[0]['loss']-old['loss'])<1e-4
            dev=rows(d/(name+'_dev.jsonl'))
            assert m['dev_n']==len(dev)==(140 if m['round']==3 else 16)
            diag={t['id']:t for t in rows(b/'bank02/diagnosis.jsonl')}
            for t,y in zip(ds[:len(dev)],dev,strict=True):
                verify_output(t,y,tok,192)
                assert diag[y['id']]['input']==y['prediction']
                add(o/'deploy.jsonl',dict(name=name,i=t['i'],id=t['id'],current=facts(t)[0],n=len(y['tokens']),
                    **status(t,y['content']),prediction=y['prediction'],diagnosis_truth=diag[y['id']]['truth']))
            receipts[name]=dict(count=r['count'],delta=r['delta'],effective=r['effective'],sha=r['sha'],err=max(x['err'] for x in ss),
                first=[ss[0][k] for k in ['loss','after','shift','norm']],tokens=sum(x['tokens'] for x in ss),dev=len(dev),empty=sum(not y['content'] for y in dev))
            if arm['feedback']:feedback[name]=True
        assert n_steps==len(steps) and len(set(v['tokens'] for v in receipts.values()))==1
    for name in feedback:
        data={}
        for part in ['F','B','E']:
            key=name+'_'+part;ys=rows(d/(key+'.jsonl'));data[key]=ys
            for t,y in zip(ts,ys,strict=True):
                verify_output(t,y,tok,192)
                if part!='F':
                    assert y['prefix']==t[part] and y['tokens']==t[part]+y['suffix']
                    assert tok.decode(y['prefix'])==t['history' if part=='E' else 'bare']
                else:assert 'prefix' not in y
        blind(o,ts,data)
    ok=dict(stage=stage,passed=True,steps=n_steps,peak=z['peak'],receipts=receipts,inputs=digest(s/'manifest.json'),api=0)
    write(o/'ok.json',ok);print(ok)
def feedback(o,stage,dk):
    by=labels(o,stage,dk)
    z=stats(by)
    write(o/'receipt.json',dict(sha=digest(o/'items.jsonl'),stats=z,source=stage,dk=dk))
    print(z)
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
