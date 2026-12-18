"""Additional control: move a single logit gradient to another training question."""
from .measure import *

from .move import swap_gradient

def other_questions(t,d,sites,batch):
    dst=[];selected=set()
    starts=(t['lens'].cumsum(0)-t['lens']).view(-1,3)[:,1].tolist()
    length=t['lens'].view(-1,3)[:,1].tolist()
    for site in sites:
        j=site["j"]
        pos=(site['token']+.5)/length[j]
        for k in range(1,len(starts)):
            other=(j+k)%len(starts)
            if other in batch:continue
            loc=[i for i in range(length[other]) if starts[other]+i not in selected and t['y'][starts[other]+i]!=d+15]
            if not loc:continue
            ix=min(loc,key=lambda i:(abs((i+.5)/length[other]-pos),i))
            new=starts[other]+ix
            selected.add(new)
            dst.append((site['positive'],new))
            break
        else:raise ValueError('no eligible recipient')
    return dst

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
            pairs=other_questions(t,d,[r for r in pos['locations'] if r['j'] in idx.tolist()],idx.tolist())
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
                    assert adjusted.grad[b,col]==0 and int(t['y'][b])!=15+d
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
    if not short:assert read(BASE/'crossshort01/done.json')['code']==sha(Path(__file__))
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
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'跨题约定.md'),short=short,files={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))

if __name__=='__main__':run(BASE/sys.argv[2],sys.argv[1]=='short')
