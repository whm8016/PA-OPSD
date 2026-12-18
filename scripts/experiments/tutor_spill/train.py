"""Single-entry gradient interventions on a verified frozen 7B replay table."""
import math,sys,json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file,save_file
from ..tutor_replay import fit as ft
from ..tutor_replay.fit import read,sha,readout,choose,loss,SEEDS

R=Path('outputs/pa_opsd/tutor_replay_20261216_r1')
F=R/'formal'
BASE=R.parent/'tutor_spill_20261216_r1'
RECEIPT='f7cc1b13d455463609fd7aea50ada46893915ce48fa4cedfbd33144424815be6'
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False)
def lines(p):return [json.loads(s) for s in p.read_text('utf8').splitlines()]
def pack():
    assert sha(F/'receipt.json')==RECEIPT
    r=read(F/'receipt.json')
    assert sha(Path(ft.__file__))==r['cfg']['files']['scripts/experiments/tutor_replay/fit.py']
    assert all(sha(F/f)==h for f,h in r['hashes'].items())
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    assert all(tok.encode(str(d),add_special_tokens=False).ids==[15+d] for d in range(10))
    data={}
    for name,src,n in [('train','train',43),('dev','probe',38)]:
        p=R/'input01'/(name+'.jsonl')
        assert sha(p)==r['cfg']['files']['inputs/edits/'+p.name]
        x=lines(p)
        t=load_file(F/(src+'.safetensors'))
        assert len(x)==len({z['id'] for z in x})==n
        assert t['lens'].tolist()==[len(e) for z in x for e in z['edits']]
        assert t['y'].tolist()==[a for z in x for e in z['edits'] for a in e]
        assert (t['rows']>=0).all() or name=='dev'
        for z in x:
            for e,text in zip(z['edits'],z['texts'],strict=True):
                ids=tok.encode(text,add_special_tokens=False).ids
                assert ids[:len(ids)-z['tail']]==z['prefix']+e
        assert all(not v.requires_grad for v in t.values())
        assert torch.allclose(t['h'].square().mean(1),torch.ones(len(t['h'])),atol=2e-6)
        data[name]=(x,t)
    (a,t),(b,u)=data.values()
    assert {x['q'] for x in a}.isdisjoint(y['q'] for y in b)
    assert {x['id'].split('||')[0] for x in a}.isdisjoint(y['id'].split('||')[0] for y in b)
    assert torch.equal(t['vocab'],u['vocab']) and set(range(15,25))<=set(t['vocab'].tolist())
    assert len(t['vocab'])==380
    return a,t,b,u

def match(seq,d):
    peers={j for j,y in enumerate(seq) if y!=d}
    pairs=[]
    for i,y in enumerate(seq):
        if y!=d or not peers:continue
        j=min(peers,key=lambda k:(abs(k-i),-k))
        peers.remove(j)
        pairs.append((i,j))
    return pairs

def positions(train,t):
    rec={}
    offset=(t['lens'].cumsum(0)-t['lens']).view(-1,3)[:,1].tolist()
    for d in range(10):
        col=t['vocab'].tolist().index(15+d)
        loc=[];total=0
        for i,x in enumerate(train):
            seq=x['edits'][1]
            total+=seq.count(15+d)
            for positive,other in match(seq,15+d):
                a,b=offset[i]+positive,offset[i]+other
                assert t['y'][a]==15+d and t['y'][b]!=15+d
                loc.append(dict(j=i,positive=a,other=b,token=positive,control=other))
        rec[str(d)]=dict(col=col,total=total,locations=loc)
    return rec

def intervention(inc,sites,col):
    if not sites:return inc
    new=inc.clone()
    new[sites,col]=inc[sites,col].detach()
    return new

def optimize(t,out,seed,key,pos=None,mode=None,locked=None,short=False):
    torch.manual_seed(seed)
    h=t['h']
    A=(torch.randn(h.shape[1],16)/math.sqrt(h.shape[1])).requires_grad_()
    B=torch.zeros(16,len(t['vocab']),requires_grad=True)
    initA=A.detach().clone()
    opt=torch.optim.AdamW([A,B],lr=.003,weight_decay=0)
    with torch.no_grad():ref=readout(t,(h@A)@B)[0]
    steps=[];choices=[];events=[]
    for epoch in range(1 if short else 3):
        with torch.no_grad():mine=choose(readout(t,(h@A)@B)[0])
        neg=mine if locked is None else torch.tensor(locked['choices'][epoch])
        choices.append(neg.tolist())
        for idx in torch.randperm(len(neg)).split(4):
            ids=idx.tolist()
            if locked is not None:assert ids==locked['steps'][len(steps)]['ids']
            opt.zero_grad(set_to_none=True)
            inc=(h@A)@B
            if pos:
                sites=[z[mode] for z in pos['locations'] if z['j'] in ids]
                col=pos['col']
            else:sites=[];col=0
            adjusted=intervention(inc,sites,col)
            if sites:
                assert torch.equal(inc,adjusted)
                inc.retain_grad();adjusted.retain_grad()
            means,_=readout(t,adjusted)
            val=loss(means,ref,'live',idx,neg)
            val.backward()
            if sites:
                keep=adjusted.grad[sites,col].clone()
                assert not torch.count_nonzero(inc.grad[sites,col])
                before=adjusted.grad.clone()
                before[sites,col]=0.
                assert torch.equal(before,inc.grad)
                assert (keep<=0).all() if mode=='positive' else (keep>=0).all()
                events.append(dict(step=len(steps)+1,sites=sites,removed=keep.tolist()))
            norm=torch.nn.utils.clip_grad_norm_([A,B],1,error_if_nonfinite=True)
            assert norm>0 and B.grad.norm()>0
            a=A.detach().clone();b=B.detach().clone()
            opt.step()
            steps.append(dict(ids=ids,epoch=epoch+1,grad=float(norm),loss=val.item(),
                              dA=float((a-A.detach()).norm()),dB=float((b-B.detach()).norm())))
            if short:break
    assert len(steps)==(1 if short else 33)
    if not short and pos:assert sum(len(z['sites']) for z in events)==3*len(pos['locations'])
    weights=out/(key+'.safetensors')
    save_file(dict(A=A.detach(),B=B.detach(),vocab=t['vocab']),weights)
    res=dict(seed=seed,mode=mode,locked=locked is not None,steps=steps,choices=choices,events=events,
             sha=sha(weights),distance=math.hypot((A.detach()-initA).norm().item(),B.detach().norm().item()))
    assert res['distance']>0
    save(out/(key+'.json'),res)
    return res

def run(out,short):
    assert __debug__
    torch.set_num_threads(3)
    out.mkdir()
    a,t,b,u=pack()
    code=sha(Path(__file__))
    pos=positions(a,t)
    cfg=dict(plan=sha(BASE/'预案.md'),code=code,receipt=RECEIPT,train=[z['id'] for z in a],
        probe=[z['id'] for z in b],cpu=True,device=str(t['h'].device),seeds=SEEDS[:1] if short else SEEDS,
        epochs=1 if short else 3,steps=1 if short else 33,lr=.003,rank=16,api=0,torch=torch.__version__)
    if not short:
        shortmeta=read(BASE/'short01/done.json')
        assert shortmeta['code']==code and shortmeta['verified']
    save(out/'config.json',cfg);save(out/'sites.json',pos)
    print('sites',[(k,v['total'],len(v['locations'])) for k,v in pos.items()],flush=True)
    orig=read(F/'1216_live.json')
    for seed in cfg['seeds']:
        dest=out/str(seed);dest.mkdir()
        base=optimize(t,dest,seed,'base',short=short)
        if seed==1216:
            assert all(x['ids']==y['ids'] for x,y in zip(base['steps'],orig['steps']))
            assert base['choices']==[e['chosen'] for e in orig['epochs']][:len(base['choices'])]
            for s,v in zip(base['steps'],orig['steps']):
                assert abs(s['loss']-v['loss'])<2e-5 and abs(s['grad']-v['grad'])<3e-4
            if not short:
                target=load_file(F/'1216_live.safetensors')
                diff=max(float((v-target[k]).abs().max()) for k,v in load_file(dest/'base.safetensors').items())
                print('max parameter deviation',diff,flush=True)
                assert diff<2e-5
        for d in (['7'] if short else list(pos)):
            if not pos[d]['locations']:continue
            for mode in ['positive','other']:
                k=d+'_'+mode
                val=optimize(t,dest,seed,k,pos[d],mode,base,short)
                if short:
                    assert val['steps'][0]['loss']==base['steps'][0]['loss'] and val['events']
                    print(mode,val['events'],val['distance'],flush=True)
                if not short and d=='7':
                    optimize(t,dest,seed,'live_'+k,pos[d],mode,None,False)
        assert len({read(dest/(k+'.json'))['sha'] for k in ['base','7_positive','7_other']})==3
        print('complete',seed,flush=True)
    save(out/'done.json',dict(verified=True,code=code,files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}))

if __name__=='__main__':
    assert sys.argv[1] in ['short','full']
    run(BASE/sys.argv[2],sys.argv[1]=='short')
