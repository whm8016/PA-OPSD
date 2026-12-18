"""Counterfactual: move equal signed logit gradients between positions of the same correction."""
from .measure import *

def swap_gradient(g,ij,col):
    out=g.clone()
    src=[x for x,y in ij]+[y for x,y in ij]
    dst=[y for x,y in ij]+[x for x,y in ij]
    assert len(src)==len(set(src))
    out[src,col]=g[dst,col]
    assert torch.equal(torch.sort(out[:,col]).values,torch.sort(g[:,col]).values)
    return out

def fit(t,dest,refdir,seed,pos,d,short):
    torch.manual_seed(seed)
    h=t['h']
    A=(torch.randn(h.shape[1],16)/math.sqrt(h.shape[1])).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    log=read(refdir/'base.json')
    with torch.no_grad():initial=readout(t,(h@A)@B)[0]
    steps=[]
    for ep in range(1 if short else 3):
        neg=torch.tensor(log['choices'][ep])
        for idx in torch.randperm(len(neg)).split(4):
            assert idx.tolist()==log['steps'][len(steps)]['ids']
            pairs=[(r['positive'],r['other']) for r in pos['locations'] if r['j'] in idx.tolist()]
            col=pos['col']
            opt.zero_grad(set_to_none=True)
            delta=(h@A)@B
            adjusted=delta.clone()
            if pairs:
                delta.retain_grad()
                adjusted.retain_grad()
                delta.register_hook(lambda g:swap_gradient(g,pairs,col))
            means=readout(t,adjusted)[0]
            val=loss(means,initial,'live',idx,neg)
            val.backward()
            gs=[]
            if pairs:
                assert torch.equal(delta.grad,swap_gradient(adjusted.grad,pairs,col))
                assert torch.equal(adjusted.grad,swap_gradient(delta.grad,pairs,col))
                for a,b in pairs:
                    assert int(t['y'][a])==d+15 and int(t['y'][b])!=d+15
                    gs.append([float(adjusted.grad[k,col]) for k in (a,b)])
            grad=torch.nn.utils.clip_grad_norm_([A,B],1.,error_if_nonfinite=True)
            assert grad>0
            opt.step()
            steps.append(dict(ids=idx.tolist(),pairs=pairs,before=gs,grad=float(grad),loss=val.item()))
            if short:break
    assert len(steps)==len(log['steps']) and steps[0]['loss']==log['steps'][0]['loss']
    path=dest/(str(d)+'.safetensors')
    save_file(dict(A=A.detach(),B=B.detach(),vocab=t['vocab']),path)
    assert not torch.equal(load_file(path)['B'],load_file(refdir/'base.safetensors')['B'])
    save(dest/(str(d)+'.json'),dict(seed=seed,d=d,steps=steps,weight=sha(path),reference=sha(refdir/'base.json')))
    return load_file(path)

def run(out,short):
    torch.set_num_threads(3)
    out.mkdir()
    a,t,b,u=pack()
    src=BASE/('short01' if short else 'full01')
    validate(src)
    pos=read(src/'sites.json')
    assert pos==positions(a,t)
    if not short:assert read(BASE/'moveshort01/done.json')['code']==sha(Path(__file__))
    dix=[u['vocab'].tolist().index(15+i) for i in range(10)]
    keep=np.array([[all(15+d not in seq for seq in z['edits']) for z in b] for d in range(10)])
    rows=[];vals=[]
    for seed in (SEEDS[:1] if short else SEEDS):
        refdir=src/str(seed);dest=out/str(seed);dest.mkdir()
        inc,rs=score(u,load_file(refdir/'base.safetensors'))
        part=relative(inc[starts(u)][:,dix].double().numpy())
        delta=[]
        for d in ([7] if short else range(10)):
            w=fit(t,dest,refdir,seed,pos[str(d)],d,short)
            z,stats=score(u,w)
            moved=relative(z[starts(u)][:,dix].double().numpy())
            delta.append(part[:,d]-moved[:,d])
            rows.append(dict(seed=seed,d=d,rel=moved[:,d].tolist(),**stats))
        vals.append(delta)
        print(seed,'finished',flush=True)
    save(out/'rows.json',rows)
    if not short:
        agg=diff_ci(np.array(vals),keep,[z['q'] for z in b])
        save(out/'summary.json',agg);print(agg['others'],agg['seven'])
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'归因约定.md'),short=short,files={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))

if __name__=='__main__':run(BASE/sys.argv[2],sys.argv[1]=='short')
