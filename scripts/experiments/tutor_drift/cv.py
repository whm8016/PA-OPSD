"""Training-side out-of-question test. No free generation, official grades, or dev data."""
from pathlib import Path
import sys,hashlib,math
import torch
from ..tutor_replay.fit import readout,loss,choose,read,write,sha,load_file,save_file,SEEDS,serialize
from ..tutor_handoff.pack import rows

ARMS=['drift','hold','shuffle','reverse','switch','live','fixed','both','ce']
def folds(data):
    key=lambda i:hashlib.sha256(('1216|'+data[i]['q']).encode()).hexdigest()
    order=sorted(range(len(data)),key=key)
    return [sorted(order[k::5]) for k in range(5)]

def subset(t,items,new_vocab):
    """Fold-specific sparse support. Fold-only logits go back into the normalizer."""
    idx=torch.tensor(items)
    seq=torch.arange(len(t['lens'])).reshape(-1,3)[idx].flatten()
    spans=torch.arange(len(t['y'])).split(t['lens'].tolist())
    pos=torch.cat([spans[i] for i in seq])
    keep=torch.isin(t['vocab'],new_vocab)
    assert torch.equal(t['vocab'][keep],new_vocab)
    small={k:t[k][pos].clone() for k in ('base','y','h','rest','other','idx')}
    small.update(lens=t['lens'][seq],vocab=new_vocab)
    vmap={i:k for k,i in enumerate(new_vocab.tolist())}
    small['rows']=torch.tensor([vmap.get(i,-1) for i in small['y'].tolist()])
    small['logits']=t['logits'][pos][:,keep].clone()
    if not keep.all():
        z=t['logits'][pos][:,~keep]
        small['rest']=torch.logaddexp(small['rest'],z.logsumexp(1))
        new,offset=z.max(1)
        key=t['vocab'][~keep][offset]
        win=(new>small['other'])|((new==small['other'])&(key<small['idx']))
        small['idx'][win]=key[win];small['other'][win]=new[win]
    return small

def schedule(arm,epoch,pre,init,prev,source,seed):
    first=choose(init)
    if not epoch or arm=='fixed':return first
    if arm=='live':return choose(pre)
    if arm=='switch':return first if epoch%2==0 else 2-first
    if arm=='shuffle':
        g=torch.Generator().manual_seed(1216+seed*7+epoch)
        return source[epoch][torch.randperm(len(first),generator=g)]
    if arm=='hold' and epoch==2:return prev
    neg=choose(pre-init)
    return 2-neg if arm=='reverse' else neg

def fit(t,u,arm,seed,d,source,short):
    torch.manual_seed(seed)
    width=t['h'].shape[1]
    A=(torch.randn(width,16)/math.sqrt(width)).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    org=A.detach().clone()
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    def calc(tab):
        return readout(tab,(tab['h']@A)@B)
    with torch.no_grad():
        init,first=calc(t)
        probe=serialize(*calc(u))
    neg=None
    all_neg=[];steps=[];rep=[]
    for epoch in range(1 if short else 3):
        with torch.no_grad():
            pre,_=calc(t)
            neg=schedule(arm,epoch,pre,init,neg,source,seed) if arm not in ['both','ce'] else choose(init)
            all_neg.append(neg)
        for batch in torch.randperm(len(init)).split(4):
            opt.zero_grad(set_to_none=True)
            m,_=calc(t)
            val=loss(m,init,arm if arm in ['both','ce'] else 'live',batch,neg)
            val.backward()
            norm=torch.nn.utils.clip_grad_norm_([A,B],1,error_if_nonfinite=True).item()
            assert norm>0
            old=B.detach().clone()
            opt.step()
            delta=(old-B).norm().item()
            assert delta>0
            steps.append(dict(epoch=epoch,ids=batch.tolist(),loss=val.item(),grad=norm,B=delta))
        with torch.no_grad():
            rep.append(dict(before=pre.tolist(),neg=neg.tolist() if arm not in ['both','ce'] else None,train=serialize(*calc(t)),held=serialize(*calc(u))))
    target=d/f'{seed}_{arm}'
    save_file(dict(A=A.detach(),B=B.detach(),vocab=t['vocab']),target.with_suffix('.safetensors'))
    w=load_file(target.with_suffix('.safetensors'))
    assert torch.equal(w['A'],A) and torch.equal(w['B'],B)
    result=dict(arm=arm,seed=seed,probe=probe,init=serialize(init,first),steps=steps,epochs=rep,norm=math.hypot((A-org).norm().item(),B.norm().item()),sha=sha(target.with_suffix('.safetensors')))
    write(target.with_suffix('.json'),result)
    return result,all_neg

def run(root,out,model,short):
    torch.set_num_threads(3)
    out.mkdir()
    assert model in ['small','joint']
    run=root.parent/'tutor_replay_20261216_r1'
    file=run/('fit01' if model=='small' else 'formal')/'train.safetensors'
    ref=read(file.parent/('done.json' if model=='small' else 'receipt.json'))['files' if model=='small' else 'hashes']
    assert sha(file)==ref[file.name]
    data=rows(run/'input01/train.jsonl')
    assert len(data)==43==len(set(x['q'] for x in data))==len(set(x['id'].split('||')[0] for x in data))
    t=load_file(file)
    assert t['y'].tolist()==[k for x in data for y in x['edits'] for k in y]
    hashes={str(x):sha(x) for x in [file,run/'input01/train.jsonl',root/'约定.md',Path(__file__),Path(__file__).parent.parent/'tutor_replay/fit.py']}
    if not short:
        prev=read(root/(model+'_short01')/'done.json')
        assert prev['hashes']==hashes and prev['short']
    sets=folds(data)
    write(out/'manifest.json',dict(model=model,inputs=hashes,sets=sets,ids=[[data[i]['j'] for i in held] for held in sets]))
    before,top=readout(t,torch.zeros_like(t['logits']))
    for i,held in enumerate(sets):
        train=[j for j in range(len(data)) if j not in held]
        if short:train,held=train[:4],held[:4]
        active=torch.tensor(sorted({v for j in train for y in data[j]['edits'] for v in y}))
        train_t=subset(t,train,active);test_t=subset(t,held,active)
        assert train_t['rows'].min()>=0
        assert not {data[k]['id'] for k in train}.intersection(data[k]['id'] for k in held)
        check,pred=readout(test_t,torch.zeros_like(test_t['logits']))
        assert torch.equal(pred,top[held]) and (check-before[held]).abs().max()<.00001
        d=out/f'fold{i}';d.mkdir()
        write(d/'index.json',dict(train=train,held=held,active=active.tolist(),masked=int((test_t['rows']<0).sum()),n=len(test_t['y'])))
        for seed in SEEDS[:1] if short else SEEDS:
            source=None;reports={}
            for arm in ARMS:
                reports[arm],path=fit(train_t,test_t,arm,seed,d,source,short)
                if arm=='drift':source=path
            for k,r in reports.items():
                assert [s['ids'] for s in r['steps']]==[s['ids'] for s in reports['drift']['steps']]
                if k not in ['both','ce']:assert r['epochs'][0]==reports['drift']['epochs'][0]
            if not short:
                assert reports['drift']['epochs'][1]==reports['hold']['epochs'][1]
                for j in range(3):
                    assert sorted(reports['drift']['epochs'][j]['neg'])==sorted(reports['shuffle']['epochs'][j]['neg'])
            print(i,seed,len(active),len(reports['drift']['steps']),reports['drift']['steps'][0]['grad'],reports['drift']['norm'],flush=True)
        if short:break
    write(out/'done.json',dict(short=short,hashes=hashes,files={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2],sys.argv[3],sys.argv[4]=='short')
