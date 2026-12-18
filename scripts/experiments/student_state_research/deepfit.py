"""CPU-only training of six matched update paths; no official tutorial scoring."""
from common import *
from sequence_data import th,Panel,prepare,BATCH,WIDTH,EPOCH,ARMS,REPS
from net import Recall,F
from concurrent.futures import ProcessPoolExecutor

def numeric(model):
    return th.cat([v.detach().ravel().double() for v in model.parameters()])
def flat(model):
    return {k:v.detach().numpy() for k,v in model.state_dict().items()}

@th.no_grad()
def verify(model,z,assets):
    # Flip all labels at and after one real query; also change all later questions.
    tok=z['token'];valid=tok>0
    cut=(tok.max(1).values//2).clamp_min(1)[:,None]
    early=(tok<=cut)&valid;late=tok>=cut
    f=lambda x:model.predict(x,*model(x,assets))
    a=f(z);b={k:v.clone() for k,v in z.items()}
    b['grade'][late]=1-b['grade'][late]
    b['query'][tok>cut]=0
    r=f(b)
    assert th.isfinite(a).all() and early.any()
    diff=float((r[early]-a[early]).abs().max())
    assert diff<=2e-6,(model.kind,diff)
    idx=th.arange(tok.shape[1]).expand_as(tok).clone()
    for i in range(len(tok)):
        for v in th.unique(tok[i]):
            if v>0:
                h=th.nonzero(tok[i]==v).ravel()
                idx[i,h]=h.flip(0)
    g={k:v[th.arange(len(tok))[:,None],idx] for k,v in z.items()}
    c=f(g)[th.arange(len(tok))[:,None],idx]
    swap=float((c[valid]-a[valid]).abs().max())
    assert swap<=2e-5,swap
    return dict(checked=int(early.sum()),future_error=diff,reversed_error=swap,later_difference=float((r[valid]-a[valid]).abs().max()))

def train(kind,seed,sizes,numeric_dim,assets,batches,rounds,smoke):
    th.manual_seed(seed)
    model=Recall(kind,sizes,numeric_dim)
    assert all(t.device.type=='cpu' for t in model.parameters())
    opt=th.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    w=numeric(model);pre=hashlib.sha256(w.numpy().tobytes()).hexdigest()
    rng=np.random.default_rng(seed)
    losses=[];checks=[];steps=0;seen=0;math_signal=None
    for epoch in range(rounds):
        total=0.;n=0
        for j in rng.permutation(len(batches)):
            z=batches[j]
            opt.zero_grad(set_to_none=True)
            s,c=model(z,assets)
            h=model.predict(z,s,c);take=z['mask'];target=z['grade'].float()
            if not steps:h.retain_grad()
            loss=F.binary_cross_entropy_with_logits(h[take],target[take])
            assert th.isfinite(loss)
            loss.backward()
            norm=th.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            size=int(take.sum())
            if kind in ('math','fusion') and math_signal is None:
                coded=int(assets[1][z['query']][take].any(-1).sum())
                grad=float(model.math.weight.grad.norm())
                if not coded:
                    assert grad==0 and th.equal(take,z['token']>0)
                else:
                    assert grad>0
                    math_signal=dict(step=steps+1,coded=coded,grad=grad)
            if steps==0:
                direct=th.where(take,(h.detach().sigmoid()-target)/size,0.)
                graderr=float((direct-h.grad).abs().max());assert graderr<1e-7
                mods={k:float(v.grad.norm()) for k,v in model.named_parameters() if v.grad is not None}
                assert mods['reader.2.weight']>0
                if kind in ('semantic','fusion'):assert mods['semantics.weight']>0
                if kind not in ('plain','gru'):assert mods['lookup.output.weight']>0
                if kind=='gru':assert mods['gru.weight_ih_l0']>0
            opt.step();steps+=1;seen+=size
            if steps==1:
                delta=float((numeric(model)-w).norm())
                assert delta>0 and float(norm)>0
                checks.append(dict(grad_norm=float(norm),first_weight_change=delta,graderr=graderr,direct_positions=size,grads=mods))
            total+=float(loss.detach())*size;n+=size
        losses.append(total/n)
    diff=float((numeric(model)-w).norm())
    assert diff>0 and (math_signal is not None or kind not in ('math','fusion'))
    model.eval()
    return model,dict(steps=steps,examples=seen,losses=losses,first=checks[0],init=pre,final_change=diff,params=len(w),math_signal=math_signal)

@th.no_grad()
def predict(model,assets,batches,who,te):
    donor=th.zeros((len(who),WIDTH))
    for z in batches['donors']:
        _,c=model(z,assets)
        take=z['mask'];donor[z['idx'][take]]=c[take]
    rows=[]
    for z in batches['te']:
        take=z['mask']
        a,c=model(z,assets)
        ids=z['idx'].numpy()
        repl=th.as_tensor(who[ids.clip(0)])
        v=th.where(repl.unsqueeze(-1)>=0,donor[repl.clamp_min(0)],c)
        _,r=model(z,assets,True)
        mask=z['mask']
        scores=[(-model.predict(z,a,k)[mask]).sigmoid().double().numpy() for k in (c,r,v)]
        rows.append(np.column_stack([ids[take.numpy()],*scores]))
    values=np.concatenate(rows);values=values[np.argsort(values[:,0])]
    assert np.array_equal(values[:,0],te) and np.isfinite(values).all()
    assert np.array_equal(values[who[te]<0,1],values[who[te]<0,3])
    if model.kind=='plain':assert np.array_equal(values[:,1],values[:,2])
    return values[:,1:]

def worker(arg):
    out,mode,f,seed,feat,donor,project,code=arg
    th.use_deterministic_algorithms(True)
    p=Panel();smoke=mode=='smoke'
    logs=[]
    for month in MONTHS[:1] if smoke else MONTHS:
        start=time.time()
        ids,batches,assets,sizes,num,other,scaler=prepare(p,source(feat),source(donor),source(project),f,month)
        if smoke:
            batches['tr']=batches['tr'][-2:]
            ids['tr']=np.sort(np.concatenate([z['idx'][z['mask']].numpy() for z in batches['tr']]))
        prefix=f'{seed}_{f}_{month}'
        pred={};stats={};weights={}
        for kind in ARMS:
            model,a=train(kind,seed,sizes,num,assets,batches['tr'],1 if smoke else EPOCH,smoke)
            assert a['examples']==len(ids['tr'])*(1 if smoke else EPOCH)
            a['visibility']=verify(model,batches['te'][-1],assets)
            mat=predict(model,assets,batches,other,ids['te'])
            for j,name in enumerate((kind,kind+'_rotate',kind+'_other')):pred[name]=mat[:,j]
            a.update(rotation_changed=int((abs(mat[:,0]-mat[:,1])>1.e-7).sum()),
                     donor_changed=int((abs(mat[:,0]-mat[:,2])>1.e-7).sum()))
            weights.update({kind+'__'+k:z for k,z in flat(model).items()})
            stats[kind]=a
        assert len({x['init'] for x in stats.values()})==1
        np.savez_compressed(out/(prefix+'_params.npz'),mean=scaler.mean_,scale=scaler.scale_,**weights)
        te=ids['te']
        np.savez_compressed(out/(prefix+'_pred.npz'),i=te,y=1-p.y[te],donor=other[te],**pred)
        np.savez_compressed(out/(prefix+'_samples.npz'),**ids)
        loss={k:float(-np.log(np.where(1-p.y[te],v,1-v)).mean()) for k,v in pred.items()}
        info=dict(fold=f,month=month,seed=seed,items=len(te),tr=len(ids['tr']),stats=stats,check_loss=loss,elapsed=time.time()-start)
        save(out/(prefix+'_checks.json'),info)
        logs.append(dict(f=f,month=month,seed=seed,n=len(te),steps=sum(v['steps'] for v in stats.values()),elapsed=info['elapsed']))
        print(prefix,len(te),round(info['elapsed'],2),flush=True)
    return logs
def run(out,mode='smoke',seed='42',smoke='',feat='features01',donor='swap01',project='semantic01'):
    assert mode in ('smoke','train','external','all')
    assert not th.cuda.is_available() and not th.cuda.is_initialized()
    seed=int(seed);assert seed in REPS
    files=[HERE/f for f in ['common.py','net.py','sequence_data.py','deepfit.py','panel.py','features.py']]
    spec=dict(torch=th.__version__,cpu=True,code={p.name:sha(p) for p in files},epochs=EPOCH,arms=ARMS,width=WIDTH,batch=BATCH,
              features=feat,donors=donor,semantic=project,seed_list=REPS,main='cross_entropy(correct), prediction miss')
    save(out/'settings.json',spec)
    sign(out,[source(x)/'status.json' for x in ('lock01',feat,donor,project)]+[DOC/'行为语义对照.md'])
    if mode!='smoke':
        assert read(source(smoke)/'settings.json')==read(out/'settings.json')
        assert read(source(smoke)/'verified.json')['smoke']
    fs={'smoke':[0],'train':range(5),'external':[5],'all':range(6)}[mode]
    assert disk()>3*2**30
    args=[(out,mode,f,seed,feat,donor,project,spec['code']) for f in fs]
    if len(args)==1:logs=worker(args[0])
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:logs=sum(pool.map(worker,args),[])
    lines(out/'samples.jsonl',logs)
    n=sum(h['n'] for h in logs)
    if mode=='all':assert n==78280
    summary=dict(seed=seed,mode=mode,smoke=mode=='smoke',fits=len(logs)*len(ARMS),n=n,steps=sum(x['steps'] for x in logs))
    save(out/'verified.json',summary);print(summary)
