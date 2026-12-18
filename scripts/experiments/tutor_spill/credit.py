"""Resolve a realized AdamW first moment at fixed states, clip factors and second moments."""
from .measure import *
from .trace_test import TRACE
from .paths import bracket_indices
from ..tutor_handoff.pack import G

def reverse_weights(denoms,clips,beta):
    carry=torch.zeros_like(denoms[0])
    out=[]
    for denom,c in zip(denoms[::-1],clips[::-1],strict=True):
        carry=denom+beta*carry
        out.append((1-beta)*c*carry)
    return out[::-1]

def reconstruct(t,short):
    seed=1216
    torch.manual_seed(seed)
    h=t['h']
    A=(torch.randn(h.shape[1],16)/math.sqrt(h.shape[1])).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    local=BASE/('short01' if short else 'full01')/str(seed)
    expected,log=collect(local,'base')
    with torch.no_grad():ref=readout(t,(h@A)@B)[0]
    denoms=[];clips=[];history=[];errors=[]
    beta,b2=opt.param_groups[0]['betas']
    for ep in range(1 if short else 3):
        with torch.no_grad():neg=choose(readout(t,(h@A)@B)[0])
        assert neg.tolist()==log['choices'][ep]
        for idx in torch.randperm(len(neg)).split(4):
            step=len(denoms)+1
            record=log['steps'][step-1]
            assert idx.tolist()==record['ids']
            opt.zero_grad(set_to_none=True)
            part=h@A
            delta=part@B
            delta.retain_grad()
            means=readout(t,delta)[0]
            value=loss(means,ref,'live',idx,neg)
            value.backward()
            raw=delta.grad.detach()
            use=torch.where(raw.abs().sum(1)>0)[0]
            history.append((use,part.detach()[use].double(),raw[use].double()))
            check=part.detach().T@raw
            errors.append(float((check-B.grad).abs().max()))
            g=torch.nn.utils.clip_grad_norm_([A,B],1.,error_if_nonfinite=True)
            clips.append(float(torch.clamp(1./(g+1e-6),max=1.)))
            assert abs(float(g)-record['grad'])<2e-5 and abs(float(value.detach())-record['loss'])<2e-6
            opt.step()
            v=opt.state[B]['exp_avg_sq'].detach().clone().double()
            denoms.append((-.003/(1-beta**step))/(v.sqrt()/math.sqrt(1-b2**step)+1.e-8))
            if short:break
    assert torch.equal(expected['B'],B) and torch.equal(expected['A'],A)
    assert max(errors)<1e-5
    coeff=reverse_weights(denoms,clips,beta)
    reconstructed=torch.zeros_like(B,dtype=torch.float64)
    digits=[t['vocab'].tolist().index(i) for i in range(15,25)]
    parts=torch.zeros(len(t['y']),16,10,dtype=torch.float64)
    for (use,features,grad),factor in zip(history,coeff,strict=True):
        reconstructed+=factor*(features.T@grad)
        parts[use]+=features[:,:,None]*grad[:,None,digits]*factor[None,:,digits]
    full_error=float((reconstructed-B.detach()).abs().max())
    digit_error=float((parts.sum(0)-B.detach()[:,digits]).abs().max())
    assert full_error<1.e-5 and digit_error<1.e-5
    return parts,dict(reconstruct=full_error,digit=digit_error,grad=max(errors),n=len(history),clip=clips)

def run(out,short):
    torch.set_num_threads(3)
    out.mkdir()
    a,t,b,u=pack()
    if not short:
        s=read(BASE/'creditshort01/done.json')
        assert s['short'] and s['entry']==sha(Path(__file__))
    pieces,check=reconstruct(t,short)
    save(out/'check.json',check)
    save_file(dict(parts=pieces),out/'parts.safetensors')
    print('weights and gradients verified',check['n'],check['reconstruct'],check['digit'],flush=True)
    if not short:
        assert read(BASE/'paths01/done.json')['source']==sha(TRACE/'verified.json')
        assert all(sha(TRACE/f)==v for f,v in read(TRACE/'verified.json')['hashes'].items())
        wp=load_file(F/'1216_live.safetensors')
        dig=wp['B'][:,[wp['vocab'].tolist().index(i) for i in range(15,25)]].double()
        tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
        src=[]
        for j,z in enumerate(a):
            for k,y in enumerate(z['edits']):
                for l,lab in enumerate(y):
                    src.append(dict(j=j,q=z['q'],branch=k,off=l,token=lab))
        assert [x['token'] for x in src]==t['y'].tolist()
        branch=torch.tensor([x['branch'] for x in src])
        summary={};events=[]
        for start in range(0,140,4):
            data=load_file(TRACE/f'batch{start:03d}.safetensors')
            for j,z in enumerate(lines(TRACE/f'batch{start:03d}.jsonl')):
                loc,_=bracket_indices(z['tokens'],z['content'],tok)
                for k in loc:
                    h=data['live'][j,k].double()
                    old=z['tokens'][k];new=int(data['live_top'][j,k])
                    events.append(dict(i=start+j+1,k=k,old=old,new=new,projected=h.tolist()))
        assert len(events)==658
        hits=[x for x in events if x['old']!=22 and x['new']==22]
        assert len(hits)==42
        for name,sub in [('all',events),('switch7',hits)]:
            H=torch.tensor([x['projected'] for x in sub],dtype=torch.float64)
            truth=H@dig
            C=torch.einsum('i,pij->pj',H.mean(0),pieces)
            err=truth.mean(0)-C.sum(0)
            assert err.abs().max()<.002
            summary[name]={}
            for d in range(10):
                pos=(branch==1)&(t['y']==d+15)
                neg=(branch==1)&~pos
                vals=[float(C[sel,d].sum()) for sel in [pos,neg,branch==0,branch==2]]
                summary[name][str(d)]=dict(original=float(truth[:,d].mean()),positive=vals[0],unmatched=vals[1],error=vals[2],wording=vals[3],
                    residual=float(err[d]),count=int(pos.sum()),positive_by_case=[dict(**src[i],amount=float(C[i,d])) for i in torch.where(pos)[0].tolist()])
            print(name,summary[name]['7'],flush=True)
        save(out/'summary.json',summary);save(out/'brackets.json',events);save(out/'positions.json',src)
    save(out/'done.json',dict(short=short,entry=sha(Path(__file__)),plan=sha(BASE/'归因约定.md'),files={z.name:sha(z) for z in out.iterdir()}))
if __name__=='__main__':
    assert sys.argv[1] in ['short','full']
    run(BASE/sys.argv[2],sys.argv[1]=='short')
