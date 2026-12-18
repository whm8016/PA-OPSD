"""CPU neural controls. Time-batch LSTM and single-layer masked self-attention."""
import time,hashlib,math
from collections import Counter,defaultdict
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch as th
import torch.nn as nn
import torch.nn.functional as f
from safetensors.torch import save_file
from . import SEED,DIR,ROOT
from .io import rows,lines,write,read,sha,use
from .stream import COL,idx,day,full_data
from .wide import SETS

D=32;B=24
TYPES=('RNN','ATT','ATTO')
REPS=(42,314,2026)
def vocab(known,it):
    # A zero embedding is reserved for every previously unseen item / tag.
    qs=sorted(known,key=int)
    labels=sorted(set(k for q in qs for k in it[q]['tags']))
    return {x:i+1 for i,x in enumerate(qs)},{x:i+1 for i,x in enumerate(labels)}

def matrix(ev,y,it,F,tr,te,features):
    train=set(tr);test=set(te)
    qmap,tmap=vocab(set(ev[j]['q'] for j in tr),it)
    train_users=set(ev[j]['u'] for j in tr);test_users=set(ev[j]['u'] for j in te)
    assert not train_users&test_users and max(train_users)<=420
    stop=max(ev[j]['t'] for j in te)
    people=sorted(train_users)+sorted(test_users)
    vocabsize=max(len(t['tags']) for t in it.values())
    n=len(people)
    shape=(n,199)
    X={k:np.zeros(shape,dtype=np.int64) for k in ('ids','q','b','count')}
    X['ids'][:]=-1
    X['tags']=np.zeros(shape+(vocabsize,),dtype=np.int64)
    for k in ('time','y','rotate','score','base'):
        X[k]=np.zeros(shape,dtype=np.float64 if k=='time' else np.float32)
    X['f']=np.zeros(shape+(len(features),),dtype=np.float32)
    ss=StandardScaler().fit(F[tr][:,features])
    vals=ss.transform(F[:,features]).clip(-6,6)*.2
    got=set();held=set()
    for j,u in enumerate(people):
        selected=[z for z in ev[199*(u-1):199*u] if z['first'] and (z['i'] in train if u in train_users else z['t']<=stop)]
        assert all(r['u']==u for r in selected)
        p=0
        for b,(t,seq) in enumerate(groupby(selected,lambda v:v['t']),start=1):
            g=sorted(list(seq),key=lambda a:int(a['q']))
            for s,e in enumerate(g):
                i=e['i'];q=e['q']
                assert e['t']==t and F[i,COL.index('peer')]>0
                v=[tmap[k] for k in it[q]['tags'] if k in tmap]
                X['ids'][j,p]=i;X['q'][j,p]=qmap.get(q,0);X['b'][j,p]=b;X['count'][j,p]=len(g)
                X['tags'][j,p,:len(v)]=v;X['time'][j,p]=day(t)
                X['y'][j,p]=y[i];X['rotate'][j,p]=y[g[s-1]['i']]
                X['score'][j,p]=float(i in train or i in test)
                z=F[i,COL.index('peer')]
                X['base'][j,p]=math.log(z)-math.log1p(-z)
                X['f'][j,p]=vals[i]
                if i in train:got.add(i)
                if i in test:held.add(i)
                p+=1
    assert got==train and held==test
    return {k:th.from_numpy(v) for k,v in X.items()},len(qmap)+1,len(tmap)+1,len(train_users)

class Track(nn.Module):
    def __init__(self,kind,Q,K,n):
        super().__init__()
        self.kind=kind
        self.tag=nn.Embedding(K,D,padding_idx=0)
        self.item=nn.Embedding(Q,D,padding_idx=0)
        self.source=nn.Sequential(nn.Linear(2*D+1,D),nn.Tanh())
        if kind=='RNN':self.state=nn.LSTM(D,D,batch_first=True)
        else:
            self.query=nn.Linear(D,D)
            self.key=nn.Linear(D,D)
            self.value=nn.Linear(D,D)
            self.empty=nn.Parameter(th.zeros(1,1,D))
        self.head=nn.Sequential(nn.Linear(3*D+(n if kind=='ATTO' else 0),D),nn.GELU(),nn.Linear(D,1))

    def forward(self,x,outcome='y'):
        ids=x['q'];b=x['b'];tags=x['tags']
        batch,length=ids.shape
        cur=self.item(ids)+self.tag(tags).sum(2)/(tags!=0).sum(2,keepdim=True).clamp_min(1)
        sign=x[outcome].unsqueeze(-1)*2-1
        z=self.source(th.cat([cur,sign*cur,sign],-1))
        if self.kind=='RNN':
            sums=cur.new_zeros(batch,length+1,D)
            sums.scatter_add_(1,b.unsqueeze(-1).expand_as(cur),z/x['count'].clamp_min(1).unsqueeze(-1))
            h,_=self.state(sums[:,1:,:])
            states=th.cat([cur.new_zeros(batch,1,D),h],dim=1)
            v=states.gather(1,(b-1).clamp_min(0).unsqueeze(-1).expand_as(cur))
        else:
            gap=b[:,:,None]-b[:,None,:]
            dt=x['time'][:,:,None]-x['time'][:,None,:]
            bias=-.08*(th.log1p(gap.clamp_min(0).float())+th.log1p(dt.clamp_min(0)).float())
            mask=bias.masked_fill((gap<=0)|(b[:,None,:]==0),float('-inf'))
            mask=f.pad(mask,(1,0),value=0.)
            all_z=th.cat([self.empty.expand(batch,-1,-1),z],dim=1)
            def heads(z):return z.reshape(batch,-1,4,D//4).transpose(1,2)
            v=f.scaled_dot_product_attention(heads(self.query(cur)),heads(self.key(all_z)),heads(self.value(all_z)),
                    attn_mask=mask[:,None,:,:],dropout_p=0.).transpose(1,2).reshape(batch,length,D)
        out=[cur,v,cur*v]
        if self.kind=='ATTO':out.append(x['f'])
        return self.head(th.cat(out,-1)).squeeze(-1)+(x['base'] if self.kind=='ATTO' else 1.36)

def crop(X,ids):
    n=int((X['ids'][ids]>=0).sum(1).max().item())
    return {k:v[ids,:n] for k,v in X.items()}

def fingerprint(net):
    h=hashlib.sha256()
    for name,p in net.named_parameters():
        h.update(name.encode());h.update(p.detach().numpy().tobytes())
    return h.hexdigest()

@th.no_grad()
def causal(net,x):
    net.eval()
    t=x['b'].amax(1,keepdim=True)
    z=net(x)
    selected=(x['b']>0)&(x['b']<=t//2+1)
    change=(x['b']>=t//2+1)
    other=net(dict(x,y=th.where(change,1-x['y'],x['y'])))
    drift=float((other[selected]-z[selected]).abs().max())
    # Reorder every set at the same time and map predictions back.
    b=x['b']
    reorder=th.argsort(b*1000-th.arange(b.shape[1])[None,:],dim=1)
    batch=th.arange(len(b))[:,None]
    alt=net({k:v[batch,reorder] for k,v in x.items()})
    d=float((z[batch,reorder]-alt).abs().max())
    assert drift<1.e-6 and d<2.e-5,(drift,d)
    return [drift,d]

def fit(args):
    out,fold,ind,folder,stream,smoke,seed=args
    th.set_num_threads(1)
    th.use_deterministic_algorithms(True)
    st=time.monotonic()
    e=rows(use(folder,f'splits{fold}.jsonl'))[ind]
    ev,y,people,it,qm=full_data(fold==5)
    F=np.load(use(stream,f'fold{fold}.npz'))['features']
    tr=e['train'];te=e['test']
    if smoke:
        users=sorted(set(ev[j]['u'] for j in tr))[:48]
        test=sorted(set(ev[j]['u'] for j in te))[:24]
        tr=[j for j in tr if ev[j]['u'] in users];te=[j for j in te if ev[j]['u'] in test]
    assert max(ev[j]['t'] for j in tr)<min(ev[j]['t'] for j in te)
    X,Q,K,n=matrix(ev,y,it,F,tr,te,idx(SETS['O']))
    cfg=dict(Q=Q,K=K,people=n,train=len(tr),test=len(te),fold=e['fold'],seed=seed,steps={},torch=str(th.__version__))
    scores={j:{} for j in te};epochs=1 if smoke else 10
    idx_test=th.arange(n,len(X['b']))
    for kind in TYPES:
        th.manual_seed(seed)
        rng=th.Generator().manual_seed(1000+seed)
        net=Track(kind,Q,K,X['f'].size(-1))
        optim=th.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
        history=[];init=fingerprint(net)
        check=crop(X,idx_test[:B])
        first=causal(net,check)
        probe={k:v.detach().clone() for k,v in net.named_parameters()}
        valid=0
        for epoch in range(epochs):
            net.train()
            who=th.randperm(n,generator=rng)
            for take in who.split(B):
                batch=crop(X,take)
                valid+=int(batch['score'].sum().item())
                assert th.equal(batch['ids']>=0,batch['score']>0)
                optim.zero_grad(set_to_none=True)
                z=net(batch);z.retain_grad()
                label=batch['y'];weight=batch['score']
                loss=(f.binary_cross_entropy_with_logits(z,label,reduction='none')*weight).sum()/weight.sum()
                loss.backward()
                diff=(z.grad-((z.detach().sigmoid()-label)*weight/weight.sum())).abs().max().item()
                assert diff<1.e-6 and (z.grad[weight==0]==0).all()
                g=th.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True).item()
                assert g>0 and np.isfinite(g)
                optim.step()
                history.append([epoch,int(weight.sum().item()),loss.item(),g,diff])
        assert valid==epochs*len(tr)
        final=fingerprint(net)
        delta=sum(float((p.detach()-probe[k]).double().square().sum()) for k,p in net.named_parameters())**.5
        assert init!=final and delta>0
        end=causal(net,check)
        asset=out/f"{e['fold']}_{seed}_{kind}.safetensors"
        save_file(net.state_dict(),str(asset))
        cfg['steps'][kind]=dict(init=init,final=final,delta=delta,epochs=epochs,valid=valid,history=history,
                       steps=len(history),lr=.003,before=first,after=end,weights=sha(asset))
        with th.no_grad():
            for jj in idx_test.split(B):
                v=crop(X,jj);mask=v['score']>0
                for arm,slot in [(kind,'y'),(kind+'R','rotate')]:
                    p=th.sigmoid(net(v,slot)[mask].double()).clamp(1.e-8,1.-1.e-8)
                    for i,a in zip(v['ids'][mask].tolist(),p.tolist(),strict=True):
                        assert arm not in scores[i]
                        scores[i][arm]=a
        print(e['fold'],seed,kind,round(time.monotonic()-st,1),valid,round(delta,3),flush=True)
    assert all(len(v)==6 for v in scores.values())
    path=e['fold']+'_'+str(seed)
    write(out/(path+'.json'),cfg)
    lines(out/(path+'.jsonl'),[dict(i=i,p=scores[i]) for i in te])
    return path

def run(out,mode,folder,stream,smoke=None,*seeds):
    specs=dict(seed=SEED,script=sha(DIR/'neural.py'),plan=sha(ROOT/'神经追踪补充约定.md'),source=sha(use(stream,'settings.json')))
    write(out/'settings.json',specs)
    cells=rows(use(folder,'samples.jsonl'))
    if mode=='smoke':cells=cells[:1]
    else:
        assert mode=='full' and specs==read(use(smoke,'settings.json'))
    seeds=[42] if mode=='smoke' else list(map(int,seeds))
    assert seeds and set(seeds)<=set(REPS)
    jobs=[(out,a['fold'],j,folder,stream,mode=='smoke',seed) for seed in seeds for a in cells
          for j in range(1 if mode=='smoke' else 5)]
    lines(out/'samples.jsonl',[dict(fold=a[1],j=a[2],source=a[3],split=sha(use(folder,'splits'+str(a[1])+'.jsonl')),
                                   seed=a[-1]) for a in jobs])
    if len(jobs)==1:done=[fit(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=min(4,len(jobs))) as pool:done=list(pool.map(fit,jobs))
    write(out/'index.json',dict(cells=done,source=folder,seeds=seeds,stream=stream))
    print(len(done),'cells')
