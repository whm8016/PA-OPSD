"""Conserve the parent probability mass per trained vocabulary row, without touching the trunk."""
from .measure import *
from ..tutor_replay.joint_eval import paired

def original(t,n):
    ids=torch.arange(3*n).repeat_interleave(t['lens'][:3*n])
    return torch.where(ids%3==0)[0]

def logp(t,ix):
    z=torch.cat((t['logits'][ix].double(),t['rest'][ix,None].double()),dim=1)
    return z.log_softmax(1)
def divergences(lp,z):
    # The conditional distribution in the unedited bucket is unchanged.
    q=lp+torch.nn.functional.pad(z,(0,1))
    return q.logsumexp(1)-(lp[:,:-1].exp()*z).sum(1)

def solve(lp,d):
    base=lp[:,:-1].exp()
    target=base.mean(0)
    bias=-d.mean(0)
    path=[]
    assert (target>0).all()
    for i in range(100):
        z=d+bias
        p=(lp+torch.nn.functional.pad(z,(0,1))).softmax(1)[:,:-1]
        avg=p.mean(0)
        grad=avg-target
        gap=(grad/target).abs().max().item()
        value=divergences(lp,z).mean()
        path.append(dict(step=i,kl=float(value),rel=gap,grad_norm=float(grad.norm())))
        if gap<1e-8:break
        # Hessian is diagonal minus the sum of probability outer products.
        h=torch.diag(avg)-(p.T@p)/len(p)
        unit=avg.sqrt()
        mat=h/(unit[:,None]*unit[None,:])
        change=torch.linalg.solve(mat,grad/unit)/unit
        scale=min(1.,4/max(float(change.abs().max()),1.e-30))
        for backtrack in range(40):
            after=divergences(lp,z-scale*change).mean()
            if after<=value-1e-4*scale*(grad@change)+1e-14:break
            scale*=.5
        else:raise ArithmeticError('Newton step')
        bias-=scale*change
    assert path[-1]['rel']<1e-6 and abs(float(grad.sum()))<1e-7
    return bias,path

def scalar(lp,raw,target):
    lo,hi=0.,1.
    assert 0<=target<=divergences(lp,raw).mean()+1e-10
    for i in range(54):
        mid=(lo+hi)/2
        if divergences(lp,mid*raw).mean()>target:hi=mid
        else:lo=mid
    assert abs(float(divergences(lp,mid*raw).mean())-target)<1e-9
    return mid

def tests(lp,inc,offset):
    z=offset.detach().clone().requires_grad_()
    raw=lp+torch.nn.functional.pad(inc+z,(0,1))
    obj=torch.nn.functional.kl_div(raw.log_softmax(1),lp.exp(),reduction='batchmean')
    obj.backward()
    delta=(raw.softmax(1)-lp.exp()).mean(0)[:-1]
    err=float((delta-z.grad).abs().max().detach())
    assert err<1e-12 and abs(float(obj.detach())-float(divergences(lp,inc+offset).mean()))<1e-12
    return dict(error=err,kl=float(obj.detach()),grad=float(z.grad.norm()))

def params(w,t):
    return (t['h']@w['A'])@w['B']

def run(out,short):
    torch.set_num_threads(2)
    out.mkdir()
    a,t,b,u=pack()
    validate(BASE/'full01')
    me=sha(Path(__file__))
    if not short:
        h=read(BASE/'calshort01/done.json')
        assert h['code']==me and h['verified']
    ix=original(t,4 if short else 43)
    if not short:assert len(ix)==517
    lp=logp(t,ix)
    proposal=sha(BASE/'校准约定.md')
    cfg=dict(source=RECEIPT,anchor=ix.tolist(),ids=[r['id'] for r in (a[:4] if short else a)],plan=proposal,
             seeds=SEEDS[:1] if short else SEEDS,api=0,short=short,stage='cpu',target='mean_forward_KL')
    save(out/'config.json',cfg)
    for seed in cfg['seeds']:
        # Keep the exact original 7B weights for the deployment seed.
        path=F/'1216_live.safetensors' if seed==1216 else BASE/'full01'/str(seed)/'base.safetensors'
        w=load_file(path)
        assert torch.equal(w['vocab'],t['vocab'])
        d=params(w,t)[ix].double()
        start=tests(lp,d,torch.zeros_like(d[0]))
        assert start['grad']>0
        offset,trace=solve(lp,d)
        end=tests(lp,d,offset)
        assert end['grad']<start['grad'] and end['kl']<start['kl']
        scale=scalar(lp,d,end['kl'])
        adj=dict(cal=offset,center=-d.mean(0),scale=torch.tensor(scale,dtype=torch.float64))
        f=out/(str(seed)+'.safetensors')
        save_file(adj,f)
        re=load_file(f)
        assert all(torch.equal(re[k],v) for k,v in adj.items())
        cases=dict(live=d,cal=d+offset,center=d+adj['center'],scale=scale*d)
        kl={k:float(divergences(lp,v).mean()) for k,v in cases.items()}
        assert kl['cal']<=kl['center']+1e-12
        rec=dict(weight=str(path),source=sha(path),output=sha(f),steps=trace,initial=start,end=end,kl=kl,
                 norm=float(offset.norm()),scale=scale)
        save(out/(str(seed)+'.json'),rec)
        print(seed,len(ix),start['grad'],end['grad'],len(trace)-1,kl,scale,flush=True)
    save(out/'done.json',dict(code=me,verified=True,files={z.name:sha(z) for z in out.iterdir()}))

def assess(src,out):
    out.mkdir()
    h=read(src/'done.json')
    assert h['verified'] and h['code']==sha(Path(__file__)) and all(sha(src/k)==v for k,v in h['files'].items())
    assert not read(src/'config.json')['short']
    a,t,b,u=pack()
    outrows=[];allstats={}
    q=[r['q'] for r in b]
    pl=logp(u,torch.arange(len(u['h'])))
    ix=original(u,len(b))
    for seed in SEEDS:
        rec=read(src/(str(seed)+'.json'))
        assert sha(Path(rec['weight']))==rec['source']
        w=load_file(rec['weight'])
        adj=load_file(src/(str(seed)+'.safetensors'))
        z=params(w,u)
        group={}
        for k,inc in dict(parent=torch.zeros_like(z),live=z,cal=z+adj['cal'].float(),scale=z*adj['scale'].float(),center=z+adj['center'].float()).items():
            m,top=readout(u,inc)
            gap=m[:,1]-torch.maximum(m[:,0],m[:,2])
            kl=divergences(pl,inc.double())
            start=starts(u)
            row=dict(seed=seed,arm=k,m=m.tolist(),top=top.tolist(),gap=gap.tolist(),kl=float(kl[ix].mean()),
                     first_kl=float(kl[start].mean()),both=int((gap>0).sum()),better_word=int((m[:,1]>m[:,2]).sum()),
                     better_orig=int((m[:,1]>m[:,0]).sum()),mean=float(gap.mean()))
            outrows.append(row)
            group[k]=row
        allstats[str(seed)]=dict(arms={k:{t:v for t,v in item.items() if t not in ['top','m','gap']} for k,item in group.items()},
            compare={k:paired(q,np.subtract(group['cal']['gap'],item['gap'])) for k,item in group.items() if k!='cal'})
    save(out/'rows.json',outrows)
    save(out/'cases.json',[dict(id=r['id'],q=r['q']) for r in b])
    save(out/'summary.json',allstats)
    save(out/'done.json',dict(code=sha(Path(__file__)),fit=sha(src/'done.json'),files={z.name:sha(z) for z in out.iterdir()}))
    print(allstats['1216']['compare'])

if __name__=='__main__':
    mode,dest=sys.argv[1:];assert mode in ('short','full','assess')
    if mode=='assess':assess(BASE/'cal01',BASE/dest)
    else:run(BASE/dest,mode=='short')
