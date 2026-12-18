"""Native next-token likelihood on a trainable sparse residual to a frozen LM."""
import math,sys,json
from pathlib import Path
import torch
from torch.nn.functional import softplus
from safetensors.torch import load_file,save_file
from .cache import data,write,sha

SEEDS=[1216,42,314,2718,2026]
ARMS=['ce','original','wording','both','fixed','live']
def read(f):return json.loads(f.read_text('utf8'))

def compress(h,y,w,vocab):
    """Collapse the unmodified vocabulary without renormalizing a shortlist."""
    z=h.float()@w.T
    base=z.gather(1,y[:,None]).flatten()
    editable=z[:,vocab]
    z[:,vocab]=-torch.inf
    other,idx=z.max(1)
    return dict(logits=editable,base=base,other=other,idx=idx,rest=z.logsumexp(1))

def pack(src,D,vocab,head):
    sizes=[];states=[];targets=[]
    for x in D:
        m=load_file(src/f"{x['split']}_{x['j']}.safetensors")
        assert torch.equal(m['0'][0],m['1'][0]) and torch.equal(m['2'][0],m['1'][0])
        for k,y in enumerate(x['edits']):
            assert len(m[str(k)])==len(y)
            sizes.append(len(y));states.append(m[str(k)]);targets+=y
    h=torch.cat(states).float()
    y=torch.tensor(targets)
    parts=[compress(f,g,head,vocab) for f,g in zip(h.split(128),y.split(128))]
    table={k:torch.cat([t[k] for t in parts]) for k in parts[0]}
    table.update(h=h/h.square().mean(1,keepdim=True).sqrt().clamp_min(1e-8),
                 rows=torch.tensor([vocab.tolist().index(y0) if y0 in vocab else -1 for y0 in targets]),
                 y=y,lens=torch.tensor(sizes),vocab=vocab)
    return table

def readout(t,r):
    logits=t['logits']+r
    rows=t['rows']
    y=t['base']+torch.where(rows>=0,r.gather(1,rows.clamp_min(0)[:,None]).flatten(),0.)
    norm=torch.logaddexp(logits.logsumexp(1),t['rest'])
    tok=y-norm
    means=torch.segment_reduce(tok,'mean',lengths=t['lens']).view(-1,3)
    with torch.no_grad():
        start=(t['lens'].cumsum(0)-t['lens'])[::3]
        a,b=logits[start].max(1);inside=t['vocab'][b]
        pred=torch.where((a>t['other'][start])|((a==t['other'][start])&(inside<t['idx'][start])),inside,t['idx'][start])
    return means,pred

def choose(m):
    return torch.where(m[:,0]>=m[:,2],0,2)

def loss(m,initial,a,idx,neg):
    q=m[idx]; ref=initial[idx]
    ce=-q[:,1]
    if a=='ce':return ce.mean()
    change=q-ref
    pref=softplus(-2*(change[:,1,None]-change[:,[0,2]]))
    if a=='both':return (ce+pref.mean(1)).mean()
    col=neg[idx]//2 if a in ('fixed','live') else torch.full_like(idx,int(a=='wording'))
    return (ce+pref.gather(1,col[:,None]).flatten()).mean()

def serialize(scores,top):
    return dict(mean=scores.tolist(),top=top.tolist())

def fit(t,u,out,arm,seed,short):
    torch.manual_seed(seed)
    d=t['h'].shape[1]
    A=(torch.randn(d,16)/math.sqrt(d)).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    A0=A.detach().clone()
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    def score(p):return readout(p,(p['h']@A)@B)
    with torch.no_grad():
        init,first=score(t)
        dev0=serialize(*score(u))
    picks=choose(init)
    records=[];updates=[]
    for epoch in range(1 if short else 3):
        with torch.no_grad():
            pre,_=score(t)
            neg=choose(pre) if arm=='live' else picks
        order=torch.randperm(len(pre))
        for batch in order.split(4):
            opt.zero_grad(set_to_none=True)
            m,_=score(t)
            value=loss(m,init,arm,batch,neg)
            value.backward()
            norm=torch.nn.utils.clip_grad_norm_([A,B],1,error_if_nonfinite=True)
            assert norm.item()>0 and B.grad.norm()>0
            a=A.detach().clone();b=B.detach().clone()
            opt.step()
            updates.append(dict(epoch=epoch+1,ids=batch.tolist(),loss=value.item(),grad=norm.item(),
                gradA=A.grad.norm().item(),gradB=B.grad.norm().item(),deltaA=(a-A).norm().item(),deltaB=(b-B).norm().item(),lr=opt.param_groups[0]['lr']))
        with torch.no_grad():
            records.append(dict(epoch=epoch+1,chosen=neg.tolist() if arm in ['fixed','live'] else None,
                          changed=int((neg!=picks).sum()) if arm=='live' else None,pre=pre.tolist(),train=serialize(*score(t)),dev=serialize(*score(u))))
    assert (B!=0).any() and (short or (A-A0).norm().item()>0)
    path=out/f'{seed}_{arm}'
    save_file(dict(A=A.detach(),B=B.detach(),vocab=t['vocab']),path.with_suffix('.safetensors'))
    w=load_file(path.with_suffix('.safetensors'))
    assert torch.equal(w['A'],A) and torch.equal(w['B'],B)
    write(path.with_suffix('.json'),dict(seed=seed,arm=arm,init=serialize(init,first),dev0=dev0,steps=updates,epochs=records,
         distance=math.hypot((A-A0).norm().item(),B.norm().item()),sha=sha(path.with_suffix('.safetensors'))))
    print(arm,seed,len(updates),round(updates[0]['grad'],5),round(updates[-1]['grad'],5),[r['changed'] for r in records],flush=True)

def run(root,name,cache,short):
    torch.set_num_threads(4)
    src=root/cache
    out=root/name;out.mkdir()
    for p,h in read(root/'input01/manifest.json').items():assert sha(Path(p))==h
    receipt=read(src/'done.json')
    assert all(sha(src/k)==h for k,h in receipt.items())
    D=data(root/'input01')
    tr,dev=D[:43],D[43:]
    if short:tr,dev=tr[:4],dev[:4]
    else:
        prior=read(root/'fitshort01/done.json')
        assert prior['short'] and prior['fit']==sha(Path(__file__))
        assert receipt['head.safetensors']==read(root/'short01/done.json')['head.safetensors']
    vocab=torch.tensor(sorted({u for x in tr for y in x['edits'] for u in y}))
    assert short or len(vocab)==380
    head=load_file(src/'head.safetensors')['weight'].float()
    t=pack(src,tr,vocab,head)
    u=pack(src,dev,vocab,head)
    del head
    save_file(t,out/'train.safetensors')
    save_file(u,out/'dev.safetensors')
    print(t['h'].shape,u['h'].shape,len(vocab),flush=True)
    for seed in SEEDS[:1] if short else SEEDS:
        for arm in ARMS:fit(t,u,out,arm,seed,short)
    write(out/'done.json',dict(short=short,fit=sha(Path(__file__)),cache=sha(src/'done.json'),agreement=sha(root/'训练约定.md'),
          files={p.name:sha(p) for p in sorted(out.iterdir())}))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],sys.argv[4]=='short')
