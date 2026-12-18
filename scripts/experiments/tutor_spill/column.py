"""Controlled trajectory replay. Keep exactly one column of B free between steps."""
from .cross import other_questions,swap_gradient
from .measure import *
from .trace_test import TRACE,candidate

def train(t,log,point,mode,d,path=None):
    torch.manual_seed(1216)
    h=t['h']
    A=(torch.randn(h.shape[1],16)/math.sqrt(h.shape[1])).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    with torch.no_grad():ref=readout(t,(h@A)@B)[0]
    events=[];states=[]
    col=point['col']
    for step,line in enumerate(log['steps']):
        ids=line['ids']
        if path is not None:
            with torch.no_grad():
                keep=B[:,col].clone()
                A.copy_(path[step][0]);B.copy_(path[step][1])
                B[:,col]=keep
        else:states.append((A.detach().clone(),B.detach().clone()))
        opt.zero_grad(set_to_none=True)
        inc=(h@A)@B
        sites=[p for p in point['locations'] if p['j'] in ids]
        pairs=[]
        if mode=='cross':pairs=other_questions(t,d,sites,ids)
        if mode=='move':pairs=[(x['positive'],x['other']) for x in sites]
        adjusted=inc.clone()
        if pairs:inc.register_hook(lambda g:swap_gradient(g,pairs,col))
        if mode in ('positive','other'):
            loc=[x[mode] for x in sites]
            if loc:adjusted[loc,col]=inc[loc,col].detach()
        assert torch.equal(inc,adjusted)
        inc.retain_grad();adjusted.retain_grad()
        m=readout(t,adjusted)[0]
        v=loss(m,ref,'live',torch.tensor(ids),torch.tensor(log['choices'][line['epoch']-1]))
        v.backward()
        expected=adjusted.grad.clone()
        if pairs:expected=swap_gradient(expected,pairs,col)
        if mode in ('positive','other') and loc:expected[loc,col]=0
        assert torch.equal(inc.grad,expected)
        if mode=='cross':assert all(adjusted.grad[b,col]==0 for a,b in pairs)
        observed=sorted({i for x in sites for i in (x['positive'],x['other'])}|{i for _,i in pairs})
        g=torch.nn.utils.clip_grad_norm_([A,B],1.,error_if_nonfinite=True)
        if mode=='original':
            assert v.item()==line['loss'] and g.item()==line['grad']
        old=B[:,col].detach().clone()
        opt.step()
        events.append(dict(step=step+1,ids=ids,grad=float(g),loss=v.item(),indices=observed,
                         pre=adjusted.grad[observed,col].tolist(),post=inc.grad[observed,col].tolist(),
                         change=float((B[:,col].detach()-old).norm())))
    return states,A.detach(),B.detach(),events

def context():
    tr=read(TRACE/'verified.json')
    assert all(sha(TRACE/x)==v for x,v in tr['hashes'].items())
    key=BASE/'credit01/brackets.json'
    assert sha(key)==read(key.parent/'done.json')['files'][key.name]
    cells=read(key)
    cache={};keys=('live','other','logits','seen','idx','y','live_top')
    data={k:[] for k in keys}
    for z in cells:
        i=z['i']-1
        a=i-i%4
        if a not in cache:cache[a]=load_file(TRACE/f'batch{a:03d}.safetensors')
        for k in keys:data[k].append(cache[a][k][i%4,z['k']])
    info={k:torch.stack(x) for k,x in data.items()}
    assert len(cells)==658 and info['y'].tolist()==[z['old'] for z in cells]
    assert info['live_top'].tolist()==[z['new'] for z in cells]
    return info

def run(out,short):
    out.mkdir()
    torch.set_num_threads(3)
    a,t,b,u=pack()
    root=BASE/('short01' if short else 'full01')
    validate(root)
    sites=positions(a,t)
    assert sites==read(root/'sites.json')
    if not short:assert read(BASE/'columnshort01/done.json')['code']==sha(Path(__file__))
    w,log=collect(root/'1216','base')
    path,A,B,steps=train(t,log,sites['7'],'original',7)
    assert torch.equal(A,w['A']) and torch.equal(B,w['B'])
    save(out/'trajectory.json',steps)
    wt=load_file(F/'1216_live.safetensors')
    assert torch.equal(t['vocab'],wt['vocab'])
    if not short:
        r=context()
        def evalcol(matrix):
            delta=(r['live'].float()@matrix.bfloat16().float()).bfloat16().float()
            return delta,candidate(r['logits'],r['other'],r['idx'],wt['vocab'],delta,r['seen'])
        origin,choice=evalcol(wt['B'])
        assert torch.equal(choice,r['live_top'])
    table={};weights={};readouts={}
    for d in ([7] if short else range(10)):
        point=sites[str(d)]
        col=point['col']
        stats={}
        for mode in ('original','other','positive','move','cross'):
            name=f'{d}_{mode}'
            _,_,alt,records=train(t,log,point,mode,d,path)
            if mode=='original':assert torch.equal(alt,B)
            else:assert not torch.equal(alt[:,col],B[:,col])
            weights[name]=alt[:,col].clone().contiguous()
            save(out/(name+'.json'),records)
            if short:continue
            matrix=wt['B'].clone()
            matrix[:,col]=alt[:,col]
            z,y=evalcol(matrix)
            if mode=='original':ref=z[:,col];orig=y
            assert torch.equal(z[:,:col],origin[:,:col]) and torch.equal(z[:,col+1:],origin[:,col+1:])
            readouts[name]=torch.stack((z[:,col],y.float()))
            stats[mode]=dict(switch_in=int(((y==15+d)&(r['y']!=15+d)).sum()),
              switch_out=int(((y!=15+d)&(r['y']==15+d)).sum()),
              eligible=int((r['y']!=15+d).sum()),changed=int((y!=r['y']).sum()),
              return_parent=int(((orig!=r['y'])&(y==r['y'])).sum()),new_change=int(((orig==r['y'])&(y!=r['y'])).sum()),
              native_mismatch=int((y!=choice).sum()),mean=float((ref-z[:,col]).mean()),absolute=float((ref-z[:,col]).abs().mean()))
        table[str(d)]=stats
        print(d,[x['switch_in'] for x in stats.values()],flush=True)
    save_file(weights,out/'columns.safetensors')
    if not short:save_file(readouts,out/'readouts.safetensors')
    save(out/'summary.json',table)
    save(out/'done.json',dict(plan=sha(BASE/'单列约定.md'),short=short,code=sha(Path(__file__)),base=sha(root/'done.json'),
        trace=sha(TRACE/'verified.json'),files={z.name:sha(z) for z in out.iterdir()}))

if __name__=='__main__':
    assert sys.argv[1] in ['short','full']
    run(BASE/sys.argv[2],sys.argv[1]=='short')
